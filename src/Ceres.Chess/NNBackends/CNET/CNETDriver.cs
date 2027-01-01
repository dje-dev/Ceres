#region License notice

/*
  This file is part of the Ceres project at https://github.com/dje-dev/ceres.
  Copyright (C) 2020- by David Elliott and the Ceres Authors.

  Ceres is free software under the terms of the GNU General Public License v3.0.
  You should have received a copy of the GNU General Public License
  along with Ceres. If not, see <http://www.gnu.org/licenses/>.
*/

#endregion

#region Using directives

using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;

using Ceres.Base.CUDA;

#endregion

namespace Ceres.Chess.NNBackends.CNET
{
  /// <summary>
  /// The functions of the CUDA driver which CNETEngine needs, called directly in nvcuda.dll or libcuda.so.1.
  /// Nothing but the NVIDIA driver has to be installed.
  /// </summary>
  internal static unsafe class CNETDriver
  {
    static readonly IntPtr library = NativeLibrary.Load(OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1");

    static IntPtr Function(string name) => NativeLibrary.GetExport(library, name);


    #region Device and context

    static readonly delegate* unmanaged<uint, int> cuInit = (delegate* unmanaged<uint, int>)Function("cuInit");
    static readonly delegate* unmanaged<int*, int, int> cuDeviceGet = (delegate* unmanaged<int*, int, int>)Function("cuDeviceGet");
    static readonly delegate* unmanaged<byte*, int, int, int> cuDeviceGetName = (delegate* unmanaged<byte*, int, int, int>)Function("cuDeviceGetName");
    static readonly delegate* unmanaged<int*, int, int, int> cuDeviceGetAttribute = (delegate* unmanaged<int*, int, int, int>)Function("cuDeviceGetAttribute");
    static readonly delegate* unmanaged<IntPtr*, int, int> cuDevicePrimaryCtxRetain = (delegate* unmanaged<IntPtr*, int, int>)Function("cuDevicePrimaryCtxRetain");
    static readonly delegate* unmanaged<int, int> cuDevicePrimaryCtxRelease = (delegate* unmanaged<int, int>)Function("cuDevicePrimaryCtxRelease_v2");
    static readonly delegate* unmanaged<IntPtr, int> cuCtxPushCurrent = (delegate* unmanaged<IntPtr, int>)Function("cuCtxPushCurrent_v2");
    static readonly delegate* unmanaged<IntPtr*, int> cuCtxPopCurrent = (delegate* unmanaged<IntPtr*, int>)Function("cuCtxPopCurrent_v2");

    // For a reserved part of the L2 cache
    static readonly bool haveReservedCache = new[] { "cuCtxCreate_v2", "cuCtxDestroy_v2", "cuCtxSetLimit", "cuStreamSetAttribute", "cuGraphKernelNodeSetAttribute" }.All(f => NativeLibrary.TryGetExport(library, f, out _));
    static readonly delegate* unmanaged<IntPtr*, uint, int, int> cuCtxCreate = haveReservedCache ? (delegate* unmanaged<IntPtr*, uint, int, int>)Function("cuCtxCreate_v2") : null;
    static readonly delegate* unmanaged<IntPtr, int> cuCtxDestroy = haveReservedCache ? (delegate* unmanaged<IntPtr, int>)Function("cuCtxDestroy_v2") : null;
    static readonly delegate* unmanaged<int, nuint, int> cuCtxSetLimit = haveReservedCache ? (delegate* unmanaged<int, nuint, int>)Function("cuCtxSetLimit") : null;
    static readonly delegate* unmanaged<IntPtr, int, Window*, int> cuStreamSetAttribute = haveReservedCache ? (delegate* unmanaged<IntPtr, int, Window*, int>)Function("cuStreamSetAttribute") : null;
    static readonly delegate* unmanaged<IntPtr, int, Window*, int> cuGraphKernelNodeSetAttribute = haveReservedCache ? (delegate* unmanaged<IntPtr, int, Window*, int>)Function("cuGraphKernelNodeSetAttribute") : null;
    const int LIMIT_PERSISTING_L2_BYTES = 6, LAUNCH_ATTRIBUTE_WINDOW = 1;

    /// <summary>
    /// Returns the device with the specified index.
    /// </summary>
    public static int Device(int index)
    {
      int device;
      Check(cuInit(0), "cuInit");
      Check(cuDeviceGet(&device, index), "cuDeviceGet");
      return device;
    }

    public static string DeviceName(int device)
    {
      byte* name = stackalloc byte[256];
      Check(cuDeviceGetName(name, 256, device), "cuDeviceGetName");
      return Marshal.PtrToStringUTF8((IntPtr)name);
    }

    // Numbers of CUdevice_attribute
    public const int NUM_SMS = 16, MEMORY_BUS_BITS = 37, L2_BYTES = 38, CAPABILITY_MAJOR = 75, CAPABILITY_MINOR = 76, MAX_PERSISTING_L2_BYTES = 108, MAX_WINDOW_BYTES = 109;

    public static int DeviceAttribute(int device, int attribute)
    {
      int value;
      Check(cuDeviceGetAttribute(&value, attribute, device), "cuDeviceGetAttribute");
      return value;
    }

    /// <summary>
    /// The context of the device which all libraries of the process share.
    /// </summary>
    public static IntPtr RetainPrimaryContext(int device)
    {
      lock (CUDADevice.InitializingCUDAContextLockObj)
      {
        IntPtr context;
        Check(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
        return context;
      }
    }


    /// <summary>
    /// The contexts with a reserved part of the L2 cache, by device.
    /// </summary>
    static readonly Dictionary<int, (IntPtr Context, int NumUsers)> contextsWithReservedCache = new();

    /// <summary>
    /// Returns a context in which a part of the L2 cache is reserved for data in the window of a kernel (see Window), or 0 if the driver
    /// refuses that. All engines of this kind share it, but nobody else: other kernels in it can use only the rest of the cache,
    /// which made them 3.6 times slower on a DGX Spark. The kernels of other contexts are not affected.
    /// </summary>
    public static IntPtr RetainContextWithReservedCache(int device, long reservedBytes)
    {
      lock (CUDADevice.InitializingCUDAContextLockObj)
      {
        if (!contextsWithReservedCache.TryGetValue(device, out (IntPtr Context, int NumUsers) shared))
        {
          IntPtr context, popped;
          if (!haveReservedCache || cuCtxCreate(&context, 0, device) != 0)
          {
            return 0;
          }
          bool good = cuCtxSetLimit(LIMIT_PERSISTING_L2_BYTES, (nuint)reservedBytes) == 0; // (the new context is current)
          cuCtxPopCurrent(&popped);
          if (!good)
          {
            cuCtxDestroy(context);
            return 0;
          }
          shared.Context = context;
        }
        contextsWithReservedCache[device] = (shared.Context, shared.NumUsers + 1);
        return shared.Context;
      }
    }

    /// <summary>
    /// The driver removes the context, and with it everything that is left in it, when nobody uses it any more.
    /// </summary>
    public static void ReleaseContext(int device, IntPtr context)
    {
      lock (CUDADevice.InitializingCUDAContextLockObj)
      {
        if (!contextsWithReservedCache.TryGetValue(device, out (IntPtr Context, int NumUsers) shared) || shared.Context != context)
        {
          cuDevicePrimaryCtxRelease(device);
        }
        else if (shared.NumUsers > 1)
        {
          contextsWithReservedCache[device] = (context, shared.NumUsers - 1);
        }
        else
        {
          contextsWithReservedCache.Remove(device);
          cuCtxDestroy(context);
        }
      }
    }


    /// <summary>
    /// Keeps other engines of this process from capturing a CUDA graph as long as it exists, or waits until they have finished.
    ///
    /// During a capture other threads must not allocate or free memory, load modules or use the default stream:
    /// either this call or the capture would fail. The runs of this engine use only streams of their own,
    /// and its graphs are not captured but built node by node, so they need no such protection.
    /// </summary>
    readonly ref struct NoCaptureScope
    {
      public NoCaptureScope() => CUDADevice.ProcessGraphCaptureRWLock.EnterReadLock();
      public void Dispose() => CUDADevice.ProcessGraphCaptureRWLock.ExitReadLock();
    }


    /// <summary>
    /// Makes a context current for the calling thread, and restores the previous one when disposed.
    /// </summary>
    public readonly ref struct ContextScope
    {
      public ContextScope(IntPtr context) => Check(cuCtxPushCurrent(context), "cuCtxPushCurrent");

      public void Dispose()
      {
        IntPtr previous;
        cuCtxPopCurrent(&previous);
      }
    }

    #endregion


    #region Modules, memory

    static readonly delegate* unmanaged<IntPtr*, byte*, int> cuModuleLoadData = (delegate* unmanaged<IntPtr*, byte*, int>)Function("cuModuleLoadData");
    static readonly delegate* unmanaged<IntPtr, int> cuModuleUnload = (delegate* unmanaged<IntPtr, int>)Function("cuModuleUnload");
    static readonly delegate* unmanaged<IntPtr*, IntPtr, byte*, int> cuModuleGetFunction = (delegate* unmanaged<IntPtr*, IntPtr, byte*, int>)Function("cuModuleGetFunction");
    static readonly delegate* unmanaged<IntPtr, int, int, int> cuFuncSetAttribute = (delegate* unmanaged<IntPtr, int, int, int>)Function("cuFuncSetAttribute");
    static readonly delegate* unmanaged<ulong*, nuint, int> cuMemAlloc = (delegate* unmanaged<ulong*, nuint, int>)Function("cuMemAlloc_v2");
    static readonly delegate* unmanaged<ulong, int> cuMemFree = (delegate* unmanaged<ulong, int>)Function("cuMemFree_v2");
    static readonly delegate* unmanaged<ulong, byte, nuint, int> cuMemsetD8 = (delegate* unmanaged<ulong, byte, nuint, int>)Function("cuMemsetD8_v2");
    static readonly delegate* unmanaged<IntPtr*, nuint, uint, int> cuMemHostAlloc = (delegate* unmanaged<IntPtr*, nuint, uint, int>)Function("cuMemHostAlloc");
    static readonly delegate* unmanaged<IntPtr, int> cuMemFreeHost = (delegate* unmanaged<IntPtr, int>)Function("cuMemFreeHost");
    static readonly delegate* unmanaged<void*, nuint, uint, int> cuMemHostRegister = (delegate* unmanaged<void*, nuint, uint, int>)Function("cuMemHostRegister_v2");
    static readonly delegate* unmanaged<void*, int> cuMemHostUnregister = (delegate* unmanaged<void*, int>)Function("cuMemHostUnregister");
    static readonly delegate* unmanaged<ulong, void*, nuint, int> cuMemcpyHtoD = (delegate* unmanaged<ulong, void*, nuint, int>)Function("cuMemcpyHtoD_v2");
    static readonly delegate* unmanaged<ulong, void*, nuint, IntPtr, int> cuMemcpyHtoDAsync = (delegate* unmanaged<ulong, void*, nuint, IntPtr, int>)Function("cuMemcpyHtoDAsync_v2");
    static readonly delegate* unmanaged<void*, ulong, nuint, IntPtr, int> cuMemcpyDtoHAsync = (delegate* unmanaged<void*, ulong, nuint, IntPtr, int>)Function("cuMemcpyDtoHAsync_v2");

    /// <summary>
    /// Loads a compiled module (cubin).
    /// </summary>
    public static IntPtr LoadModule(ReadOnlySpan<byte> image, string name)
    {
      using NoCaptureScope scope = new();
      IntPtr module;
      fixed (byte* p = image)
      {
        Check(cuModuleLoadData(&module, p), $"cuModuleLoadData ({name})");
      }
      return module;
    }

    public static void UnloadModule(IntPtr module)
    {
      using NoCaptureScope scope = new();
      cuModuleUnload(module);
    }

    /// <summary>
    /// Returns a kernel, prepared for the amount of dynamic shared memory it needs.
    /// </summary>
    public static IntPtr GetFunction(IntPtr module, string name, int sharedBytes)
    {
      const int MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;

      IntPtr function;
      fixed (byte* p = Encoding.ASCII.GetBytes(name + '\0'))
      {
        Check(cuModuleGetFunction(&function, module, p), $"cuModuleGetFunction ({name})");
      }
      if (sharedBytes > 0)
      {
        Check(cuFuncSetAttribute(function, MAX_DYNAMIC_SHARED_SIZE_BYTES, sharedBytes), $"cuFuncSetAttribute ({name})");
      }
      return function;
    }

    public static ulong Allocate(long bytes)
    {
      using NoCaptureScope scope = new();
      ulong address;
      Check(cuMemAlloc(&address, (nuint)bytes), $"cuMemAlloc ({bytes / 1_000_000} MB)");
      Check(cuMemsetD8(address, 0, (nuint)bytes), "cuMemsetD8");
      return address;
    }

    public static void Free(ulong address)
    {
      using NoCaptureScope scope = new();
      cuMemFree(address);
    }

    const uint PORTABLE = 1; // host memory which is usable from every context

    /// <summary>
    /// Allocates host memory from which and to which the device can copy by itself.
    /// </summary>
    public static IntPtr AllocatePinned(long bytes)
    {
      using NoCaptureScope scope = new();
      IntPtr p;
      Check(cuMemHostAlloc(&p, (nuint)bytes, PORTABLE), $"cuMemHostAlloc ({bytes / 1_000_000} MB)");
      new Span<byte>((void*)p, checked((int)bytes)).Clear();
      return p;
    }

    public static void FreePinned(IntPtr p)
    {
      using NoCaptureScope scope = new();
      cuMemFreeHost(p);
    }

    /// <summary>
    /// Makes existing host memory (which must not move) such that the device can copy from it by itself. Works only once
    /// for the same memory (but then for all devices), and it must not share a page with other memory for which this was done.
    /// </summary>
    /// <returns>if successful (not every platform supports this)</returns>
    public static bool TryRegisterPinned(IntPtr p, long bytes)
    {
      using NoCaptureScope scope = new();
      return cuMemHostRegister((void*)p, (nuint)bytes, PORTABLE) == 0;
    }

    public static void UnregisterPinned(IntPtr p)
    {
      using NoCaptureScope scope = new();
      cuMemHostUnregister((void*)p);
    }

    public static void CopyToDevice<T>(ulong to, ReadOnlySpan<T> from) where T : unmanaged
    {
      using NoCaptureScope scope = new();
      fixed (T* p = from)
      {
        Check(cuMemcpyHtoD(to, p, (nuint)((long)from.Length * sizeof(T))), "cuMemcpyHtoD");
      }
    }

    public static void CopyToDeviceAsync(ulong to, IntPtr from, long bytes, IntPtr stream)
      => Check(cuMemcpyHtoDAsync(to, (void*)from, (nuint)bytes, stream), "cuMemcpyHtoDAsync");

    public static void CopyToHostAsync(IntPtr to, ulong from, long bytes, IntPtr stream)
      => Check(cuMemcpyDtoHAsync((void*)to, from, (nuint)bytes, stream), "cuMemcpyDtoHAsync");

    #endregion


    #region Streams, events, launches

    static readonly delegate* unmanaged<IntPtr*, uint, int> cuStreamCreate = (delegate* unmanaged<IntPtr*, uint, int>)Function("cuStreamCreate");
    static readonly delegate* unmanaged<IntPtr, int> cuStreamDestroy = (delegate* unmanaged<IntPtr, int>)Function("cuStreamDestroy_v2");
    static readonly delegate* unmanaged<IntPtr, int> cuStreamSynchronize = (delegate* unmanaged<IntPtr, int>)Function("cuStreamSynchronize");
    static readonly delegate* unmanaged<IntPtr, IntPtr, uint, int> cuStreamWaitEvent = (delegate* unmanaged<IntPtr, IntPtr, uint, int>)Function("cuStreamWaitEvent");
    static readonly delegate* unmanaged<IntPtr*, uint, int> cuEventCreate = (delegate* unmanaged<IntPtr*, uint, int>)Function("cuEventCreate");
    static readonly delegate* unmanaged<IntPtr, int> cuEventDestroy = (delegate* unmanaged<IntPtr, int>)Function("cuEventDestroy_v2");
    static readonly delegate* unmanaged<IntPtr, IntPtr, int> cuEventRecord = (delegate* unmanaged<IntPtr, IntPtr, int>)Function("cuEventRecord");
    static readonly delegate* unmanaged<IntPtr, int> cuEventSynchronize = (delegate* unmanaged<IntPtr, int>)Function("cuEventSynchronize");
    static readonly delegate* unmanaged<IntPtr, uint, uint, uint, uint, uint, uint, uint, IntPtr, void**, void**, int> cuLaunchKernel
      = (delegate* unmanaged<IntPtr, uint, uint, uint, uint, uint, uint, uint, IntPtr, void**, void**, int>)Function("cuLaunchKernel");

    public static IntPtr CreateStream()
    {
      IntPtr stream;
      Check(cuStreamCreate(&stream, 0), "cuStreamCreate");
      return stream;
    }

    public static void DestroyStream(IntPtr stream) => cuStreamDestroy(stream);
    public static void Synchronize(IntPtr stream) => Check(cuStreamSynchronize(stream), "cuStreamSynchronize");

    /// <summary>
    /// Waits for a stream before its resources are freed. After an error on the device (such as an illegal address) every call
    /// returns this error again, therefore it is of no interest here.
    /// </summary>
    public static void SynchronizeBeforeFreeing(IntPtr stream) => cuStreamSynchronize(stream);

    /// <param name="sleepWhileWaiting">if a thread which waits for the event sleeps. Otherwise it keeps asking the device, which notices the event a little earlier, but occupies a CPU core</param>
    public static IntPtr CreateEvent(bool sleepWhileWaiting = false)
    {
      const uint BLOCKING_SYNC = 1, DISABLE_TIMING = 2;

      IntPtr e;
      Check(cuEventCreate(&e, DISABLE_TIMING | (sleepWhileWaiting ? BLOCKING_SYNC : 0)), "cuEventCreate");
      return e;
    }

    public static void DestroyEvent(IntPtr e) => cuEventDestroy(e);
    public static void RecordEvent(IntPtr e, IntPtr stream) => Check(cuEventRecord(e, stream), "cuEventRecord");
    public static void SynchronizeEvent(IntPtr e) => Check(cuEventSynchronize(e), "cuEventSynchronize");
    public static void StreamWaitForEvent(IntPtr stream, IntPtr e) => Check(cuStreamWaitEvent(stream, e, 0), "cuStreamWaitEvent");

    /// <summary>
    /// CUlaunchAttributeValue of the driver with a CUaccessPolicyWindow: which data a kernel keeps in the reserved part of the L2 cache.
    /// </summary>
    [StructLayout(LayoutKind.Explicit, Size = 64)]
    struct Window
    {
      [FieldOffset(0)] public ulong Address;
      [FieldOffset(8)] public nuint Bytes;
      [FieldOffset(16)] public float Share; // of the lines in the window
      [FieldOffset(20)] public int Inside;
      [FieldOffset(24)] public int Outside;

      public Window(ulong address, long bytes)
      {
        const int NORMAL = 0, PERSISTING = 2;

        (Address, Bytes, Share, Inside, Outside) = (address, (nuint)bytes, 1, PERSISTING, NORMAL);
      }
    }

    /// <summary>
    /// Sets the data which kernels launched in the stream from now on keep in the reserved part of the L2 cache. Returns false if the
    /// driver refuses that. Then the reserved part is given back, because it would only take cache away from the kernels.
    /// </summary>
    public static bool SetWindow(IntPtr stream, ulong address, long bytes)
    {
      Window window = new(address, bytes);
      if (cuStreamSetAttribute(stream, LAUNCH_ATTRIBUTE_WINDOW, &window) == 0)
      {
        return true;
      }
      cuCtxSetLimit(LIMIT_PERSISTING_L2_BYTES, 0);
      return false;
    }

    public static void LaunchKernel(in CNETLaunch l, IntPtr stream)
      => Check(cuLaunchKernel(l.Function, l.GridX, l.GridY, 1, l.Threads, 1, 1, l.Shared, stream, (void**)l.Arguments, null), $"cuLaunchKernel ({l.Kernel})");

    #endregion


    #region Graphs

    /// <summary>
    /// CUDA_KERNEL_NODE_PARAMS_v2 of the driver.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    struct KernelNode
    {
      public IntPtr Function;
      public uint GridX, GridY, GridZ, BlockX, BlockY, BlockZ, Shared;
      public IntPtr Arguments, Extra, Kernel, Context;
    }

    static readonly bool haveGraphs = NativeLibrary.TryGetExport(library, "cuGraphAddKernelNode_v2", out _)
                                   && NativeLibrary.TryGetExport(library, "cuGraphInstantiateWithFlags", out _);

    static readonly delegate* unmanaged<IntPtr*, uint, int> cuGraphCreate = haveGraphs ? (delegate* unmanaged<IntPtr*, uint, int>)Function("cuGraphCreate") : null;
    static readonly delegate* unmanaged<IntPtr*, IntPtr, IntPtr*, nuint, KernelNode*, int> cuGraphAddKernelNode
      = haveGraphs ? (delegate* unmanaged<IntPtr*, IntPtr, IntPtr*, nuint, KernelNode*, int>)Function("cuGraphAddKernelNode_v2") : null;
    static readonly delegate* unmanaged<IntPtr*, IntPtr, ulong, int> cuGraphInstantiateWithFlags
      = haveGraphs ? (delegate* unmanaged<IntPtr*, IntPtr, ulong, int>)Function("cuGraphInstantiateWithFlags") : null;
    static readonly delegate* unmanaged<IntPtr, IntPtr, int> cuGraphLaunch = haveGraphs ? (delegate* unmanaged<IntPtr, IntPtr, int>)Function("cuGraphLaunch") : null;
    static readonly delegate* unmanaged<IntPtr, int> cuGraphDestroy = haveGraphs ? (delegate* unmanaged<IntPtr, int>)Function("cuGraphDestroy") : null;
    static readonly delegate* unmanaged<IntPtr, int> cuGraphExecDestroy = haveGraphs ? (delegate* unmanaged<IntPtr, int>)Function("cuGraphExecDestroy") : null;

    /// <summary>
    /// Makes a CUDA graph of kernels which run one after the other. Returns 0 if the driver cannot do it.
    /// windowBytes: how much data from windowAddress on the kernels keep in the reserved part of the L2 cache, or 0.
    /// </summary>
    public static IntPtr CreateGraph(ReadOnlySpan<CNETLaunch> launches, ulong windowAddress, long windowBytes)
    {
      using NoCaptureScope scope = new(); // (it allocates memory)
      IntPtr graph, executable = 0;
      if (!haveGraphs || cuGraphCreate(&graph, 0) != 0)
      {
        return 0;
      }

      Window window = new(windowAddress, windowBytes);
      IntPtr previous = 0;
      bool good = true;
      foreach (ref readonly CNETLaunch l in launches)
      {
        KernelNode parameters = new()
        {
          Function = l.Function,
          GridX = l.GridX,
          GridY = l.GridY,
          GridZ = 1,
          BlockX = l.Threads,
          BlockY = 1,
          BlockZ = 1,
          Shared = l.Shared,
          Arguments = l.Arguments
        };
        IntPtr node;
        good = cuGraphAddKernelNode(&node, graph, previous == 0 ? null : &previous, previous == 0 ? 0u : 1u, &parameters) == 0
            && (windowBytes == 0 || cuGraphKernelNodeSetAttribute(node, LAUNCH_ATTRIBUTE_WINDOW, &window) == 0);
        if (!good)
        {
          break;
        }
        previous = node;
      }

      good = good && cuGraphInstantiateWithFlags(&executable, graph, 0) == 0;
      cuGraphDestroy(graph);
      return good ? executable : 0;
    }

    public static void LaunchGraph(IntPtr executable, IntPtr stream) => Check(cuGraphLaunch(executable, stream), "cuGraphLaunch");
    public static void DestroyGraph(IntPtr executable)
    {
      using NoCaptureScope scope = new();
      cuGraphExecDestroy(executable);
    }

    #endregion


    static readonly delegate* unmanaged<int, byte**, int> cuGetErrorName = (delegate* unmanaged<int, byte**, int>)Function("cuGetErrorName");

    static void Check(int result, string what)
    {
      const int FIRST_FATAL_ERROR = 714, LAST_FATAL_ERROR = 719, ILLEGAL_ADDRESS = 700, LAUNCH_TIMEOUT = 702;

      if (result != 0)
      {
        byte* name = null;
        cuGetErrorName(result, &name);

        // After an error on the device (illegal address, illegal instruction, ...) CUDA refuses everything until the process ends.
        string hint = result is ILLEGAL_ADDRESS or LAUNCH_TIMEOUT or (>= FIRST_FATAL_ERROR and <= LAST_FATAL_ERROR) ? " CUDA cannot be used any more by this process, the program has to be restarted." : null;
        throw new Exception($"{what} failed: {(name == null ? "error" : Marshal.PtrToStringUTF8((IntPtr)name))} ({result}).{hint}");
      }
    }
  }


  /// <summary>
  /// One launch of a kernel with its arguments (an array of pointers to the values, in unmanaged memory).
  /// </summary>
  internal readonly record struct CNETLaunch(string Kernel, IntPtr Function, uint GridX, uint GridY, uint Threads, uint Shared, IntPtr Arguments);
}
