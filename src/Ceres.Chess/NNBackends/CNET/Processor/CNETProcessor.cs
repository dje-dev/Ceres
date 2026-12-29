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
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

#endregion

namespace Ceres.Chess.NNBackends.CNET.Processor
{
  /// <summary>
  /// The machine code with which nets run on the processor (CPU), and what is needed to call it.
  ///
  /// C# has no access to all the instructions which make this fast (matrix products on Arm, the AVX-512 form
  /// of VNNI). Therefore the calculation is written in C (folder Kernels/Source, compiled by make_block.sh)
  /// and is a resource of this assembly: one block of code of less than 100 KB for each kind of processor,
  /// the same for Windows and Linux and for all nets. A block only calculates. It calls no library and no
  /// operating system, and changes nothing in itself; memory and threads come from here.
  /// </summary>
  internal static unsafe class CNETProcessor
  {
    /// <summary>
    /// Kinds of processors for which there is a block. (The numbers are in the blocks.)
    /// </summary>
    internal enum Kind { Arm64, AVX2, AVXVNNI, AVX512 };

    /// <summary>
    /// The functions of a block. All memory which they get begins at a multiple of ALIGNMENT bytes.
    /// </summary>
    internal sealed class Block
    {
      internal Kind Kind;

      /// <summary>
      /// (constants, bytes, sizes): whether a net with these constants can be run (the first 64 bytes are
      /// enough), and the bytes for the net, for a team of threads and for the arrays of a team, and the
      /// number of results per position.
      /// </summary>
      internal delegate* unmanaged<byte*, long, long*, long> Need;

      /// <summary>
      /// (constants, bytes, net): puts the constants into the order of this processor; not 0 if everything
      /// fitted.
      /// </summary>
      internal delegate* unmanaged<byte*, long, void*, long> Load;

      /// <summary>
      /// (team, arrays, net, threads, yield): prepares 1, 2, 4 ... 32 threads which calculate positions
      /// together.
      /// </summary>
      internal delegate* unmanaged<void*, void*, void*, int, void*, void> Team;

      /// <summary>
      /// (net, position, moves, results, team, id): calculates a position; to be called by each thread of the
      /// team. Without moves (null) policy and action are calculated for all moves of the pieces of the side
      /// to move.
      /// </summary>
      internal delegate* unmanaged<void*, byte*, short*, float*, void*, int, void> Run;

      /// <summary>
      /// (numbers, n, result): converts numbers to half precision.
      /// </summary>
      internal delegate* unmanaged<float*, long, Half*, void> ToHalf;
    }

    internal const int ALIGNMENT = 128;

    const string RESOURCE_PREFIX = "Ceres.Chess.NNBackends.CNET.Processor.Kernels.processor-";

    /// <summary>
    /// Environment variable with which another kind can be chosen, for tests ("avx2" on a processor which can
    /// do more).
    /// </summary>
    const string KIND_VARIABLE = "CERES_PROCESSOR_KIND";

    static readonly Lazy<Block> block = new(LoadBlock);

    /// <summary>
    /// The functions for this processor. Throws an exception if there are none.
    /// </summary>
    internal static Block Functions => block.Value;

    /// <summary>
    /// Function of the operating system which lets other threads go first.
    /// </summary>
    internal static readonly IntPtr YieldFunction = OperatingSystem.IsWindows()
      ? NativeLibrary.GetExport(NativeLibrary.Load("kernel32"), "SwitchToThread")
      : NativeLibrary.TryLoad("libc.so.6", out IntPtr libc) ? NativeLibrary.GetExport(libc, "sched_yield") : IntPtr.Zero;


    #region Kind of processor

    /// <summary>
    /// Description of the processor and the instructions which are used.
    /// </summary>
    internal static string Description => $"{Name()}, {Functions.Kind switch
    {
      Kind.Arm64 => "Arm matrix instructions",
      Kind.AVX2 => "AVX2",
      Kind.AVXVNNI => "AVX-VNNI",
      _ => "AVX-512 VNNI"
    }}";


    static Kind FindKind()
    {
      List<Kind> possible = new(); // the best one last
      if (RuntimeInformation.ProcessArchitecture == Architecture.X64)
      {
        const int F16C_BIT = 29, AVX512_VNNI_BIT = 11, AVX_VNNI_BIT = 4;
        (int highestSubleaf, _, int ecx, _) = X86Base.CpuId(7, 0);

        if (Avx2.IsSupported && Fma.IsSupported && (X86Base.CpuId(1, 0).Ecx >> F16C_BIT & 1) == 1)
        {
          possible.Add(Kind.AVX2);
          if (highestSubleaf >= 1 && (X86Base.CpuId(7, 1).Eax >> AVX_VNNI_BIT & 1) == 1)
          {
            possible.Add(Kind.AVXVNNI);
          }

          // (.NET has no name for the VNNI instructions of AVX-512, the only ones which a Zen 4 has.)
          if (Avx512F.IsSupported && Avx512F.VL.IsSupported && Avx512BW.IsSupported && Avx512DQ.IsSupported
           && (ecx >> AVX512_VNNI_BIT & 1) == 1)
          {
            possible.Add(Kind.AVX512);
          }
        }
      }
      else if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64 && OperatingSystem.IsLinux())
      {
        const int HWCAP = 16, HWCAP2 = 26;            // which question for getauxval
        const ulong HALF_PRECISION = 1 << 10 | 1 << 23; // asimdhp and asimdfhm
        const ulong MATRICES = 1 << 13 | 1 << 14;       // i8mm and bf16
        if ((getauxval(HWCAP) & HALF_PRECISION) == HALF_PRECISION && (getauxval(HWCAP2) & MATRICES) == MATRICES)
        {
          possible.Add(Kind.Arm64);
        }
      }

      if (possible.Count == 0)
      {
        throw new Exception($"The CNET engine cannot run on this processor ({Name()}, {RuntimeInformation.OSArchitecture}, "
                          + $"{RuntimeInformation.OSDescription}). It needs AVX2 (nearly every x64 processor since 2015), "
                          + "or Arm with matrix instructions (i8mm, bf16) under Linux.");
      }

      return Enum.TryParse(Environment.GetEnvironmentVariable(KIND_VARIABLE), true, out Kind wanted) && possible.Contains(wanted)
           ? wanted : possible[^1];
    }


    static string Name()
    {
      const int FIRST_LEAF_NAME = unchecked((int)0x80000002), NUM_LEAVES_NAME = 3;

      if (!X86Base.IsSupported)
      {
        return "Arm processor";
      }

      Span<int> name = stackalloc int[4 * NUM_LEAVES_NAME];
      for (int i = 0; i < NUM_LEAVES_NAME; i++)
      {
        (name[4 * i], name[4 * i + 1], name[4 * i + 2], name[4 * i + 3]) = X86Base.CpuId(FIRST_LEAF_NAME + i, 0);
      }
      return System.Text.Encoding.ASCII.GetString(MemoryMarshal.AsBytes(name)).Trim('\0', ' ');
    }


    [DllImport("libc")] static extern ulong getauxval(ulong type);

    #endregion


    #region Loading

    static Block LoadBlock()
    {
      const int MARK = 0x42555043, VERSION = 2, FIRST_FUNCTION = 4, NUM_FUNCTIONS = 6;
      const int NEED = 0, LOAD = 1, TEAM = 2, RUN = 3, HALVES = 5;

      Kind kind = FindKind();
      string name = RESOURCE_PREFIX + kind.ToString().ToLowerInvariant() + ".bin";
      using Stream stream = typeof(CNETProcessor).Assembly.GetManifestResourceStream(name) ?? throw new Exception($"Resource {name} is missing.");
      byte[] code = new byte[stream.Length];
      stream.ReadExactly(code);

      // Table at the beginning: mark, version, kind, size, offsets of the functions; on x64 the same
      // functions again for the calling convention of Windows.
      ReadOnlySpan<int> table = MemoryMarshal.Cast<byte, int>(code.AsSpan(0, 64));
      if (table[0] != MARK || table[1] != VERSION || table[2] != (int)kind || table[3] != code.Length)
      {
        throw new Exception($"Resource {name} is not the machine code which this version of Ceres needs.");
      }

      byte* start = (byte*)MakeExecutable(code);
      bool windowsConvention = kind != Kind.Arm64 && OperatingSystem.IsWindows();
      int first = FIRST_FUNCTION + (windowsConvention ? NUM_FUNCTIONS : 0);
      return new Block()
      {
        Kind = kind,
        Need = (delegate* unmanaged<byte*, long, long*, long>)(start + table[first + NEED]),
        Load = (delegate* unmanaged<byte*, long, void*, long>)(start + table[first + LOAD]),
        Team = (delegate* unmanaged<void*, void*, void*, int, void*, void>)(start + table[first + TEAM]),
        Run = (delegate* unmanaged<void*, byte*, short*, float*, void*, int, void>)(start + table[first + RUN]),
        ToHalf = (delegate* unmanaged<float*, long, Half*, void>)(start + table[first + HALVES])
      };
    }


    /// <summary>
    /// Copies code to memory of its own, which is then made executable and no longer writable (as the runtime
    /// does with its own code). It stays there until the process ends.
    /// </summary>
    static void* MakeExecutable(byte[] code)
    {
      nuint bytes = (nuint)code.Length;
      if (OperatingSystem.IsWindows())
      {
        const uint COMMIT_AND_RESERVE = 0x3000, READ_WRITE = 0x04, EXECUTE_READ = 0x20;

        void* memory = VirtualAlloc(null, bytes, COMMIT_AND_RESERVE, READ_WRITE);
        if (memory == null)
        {
          throw new OutOfMemoryException();
        }
        Marshal.Copy(code, 0, (IntPtr)memory, code.Length);
        if (!VirtualProtect(memory, bytes, EXECUTE_READ, out _))
        {
          throw new Exception($"Windows does not allow to run the machine code of the CNET engine (error {Marshal.GetLastPInvokeError()}).");
        }
        FlushInstructionCache(GetCurrentProcess(), memory, bytes);
        return memory;
      }
      else
      {
        const int READ = 1, WRITE = 2, EXECUTE = 4, PRIVATE_ANONYMOUS = 0x22;

        void* memory = mmap(null, bytes, READ | WRITE, PRIVATE_ANONYMOUS, -1, 0);
        if ((IntPtr)memory == -1)
        {
          throw new OutOfMemoryException();
        }
        Marshal.Copy(code, 0, (IntPtr)memory, code.Length);
        if (mprotect(memory, bytes, READ | EXECUTE) != 0)
        {
          throw new Exception($"The operating system does not allow to run the machine code of the CNET engine (error {Marshal.GetLastPInvokeError()}).");
        }
        if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
        {
          __clear_cache(memory, (byte*)memory + bytes);
        }
        return memory;
      }
    }


    [DllImport("kernel32", SetLastError = true)] static extern void* VirtualAlloc(void* address, nuint bytes, uint type, uint protection);
    [DllImport("kernel32", SetLastError = true)] static extern bool VirtualProtect(void* address, nuint bytes, uint protection, out uint oldProtection);
    [DllImport("kernel32")] static extern bool FlushInstructionCache(IntPtr process, void* address, nuint bytes);
    [DllImport("kernel32")] static extern IntPtr GetCurrentProcess();

    [DllImport("libc", SetLastError = true)] static extern void* mmap(void* address, nuint bytes, int protection, int flags, int file, long offset);
    [DllImport("libc", SetLastError = true)] static extern int mprotect(void* address, nuint bytes, int protection);
    [DllImport("libgcc_s.so.1")] static extern void __clear_cache(void* begin, void* end);

    #endregion
  }
}
