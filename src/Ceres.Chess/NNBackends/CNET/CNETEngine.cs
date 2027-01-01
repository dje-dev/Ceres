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
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;

using static Ceres.Chess.NNBackends.CNET.CNETDriver;

#endregion

namespace Ceres.Chess.NNBackends.CNET
{
  /// <summary>
  /// Runs an int8 Ceres net with CUDA kernels which were written for its kind of net: no TensorRT, no building of engines,
  /// any batch size. The weights, the compiled kernels and the plan how to run them come from a .cnet file (see CNETFile).
  ///
  /// The engine evaluates runs of up to MaxRunSize positions (usually one or two for every SM of the device; which is better
  /// is measured when the engine is created). Input and results of a run have a slot. While a run computes, the input
  /// of the next one can be uploaded to another slot, the next run can be queued, and the results of the previous one
  /// can be read. All kernels go through one stream, therefore the intermediate results are shared by all slots.
  ///
  /// Results do not depend on the size of the run or the place of a position in it.
  /// An instance must be used by one thread at a time.
  /// </summary>
  public sealed unsafe class CNETEngine : IDisposable
  {
    /// <summary>
    /// Number of independent input and result buffers.
    /// </summary>
    public const int NUM_SLOTS = 3;

    /// <summary>
    /// Each output begins at a multiple of this number of elements in the results of a run.
    /// </summary>
    public const int OUTPUT_ALIGNMENT = 128;

    /// <summary>
    /// Runs are filled up to 2, 4 or a multiple of this number of positions, which costs hardly any time,
    /// so that only few different CUDA graphs are needed. (The kernels work on pairs of positions.)
    /// </summary>
    const int RUN_SIZE_MULTIPLE = 8;

    /// <summary>
    /// Up to this number of engines in the process (the two of a search), a thread which waits for a run keeps asking the device.
    /// If there are more, they wait for each other most of the time, therefore the threads sleep and leave the CPU cores to others.
    /// Sleeping has its price: waking up makes a run of 5 milliseconds 0.7% longer.
    /// </summary>
    const int MAX_ENGINES_SPINNING = 2;

    /// <summary>
    /// Number of engines in this process.
    /// </summary>
    static int numEngines;

    /// <summary>
    /// Names of the buffers with the constants (weights) and with the input in the plan. (Those of the outputs have the names of the outputs.)
    /// </summary>
    const string CONSTANTS = "W", INPUT = "input";

    /// <summary>
    /// Environment variable which prevents that a part of the L2 cache is reserved if it is "0".
    /// </summary>
    const string RESERVED_CACHE_VARIABLE = "CERES_CNET_RESERVED_CACHE";

    /// <summary>
    /// Buffers of one run.
    /// </summary>
    sealed class Slot
    {
      internal IntPtr PinnedInput, PinnedOutput;
      internal ulong Input, Output;
      internal IntPtr Uploaded, Computed; // events
      internal IntPtr Done, DoneSpinning, DoneSleeping; // Done: the one of the two which the run in progress uses
      internal readonly Dictionary<int, CNETLaunch[]> Launches = new();
      internal readonly Dictionary<int, IntPtr> Graphs = new();
    }

    /// <summary>
    /// Name of the device, for messages.
    /// </summary>
    public readonly string DeviceName;

    /// <summary>
    /// The input of the net: name and number of bytes per position.
    /// </summary>
    public readonly (string Name, int Size) Input;

    /// <summary>
    /// The outputs of the net (FP16) in the order in which they stand in the results of a run: names and number of elements per position.
    /// </summary>
    public readonly (string Name, int Size)[] Outputs;

    /// <summary>
    /// Largest number of positions in a run.
    /// </summary>
    public int MaxRunSize { get; private set; }

    /// <summary>
    /// Runs of up to this number of positions leave most of the device idle, so that two engines can compute such runs at the same time
    /// in hardly more time than one of them: 0.89 instead of 1.68 ms for 2 x 32 positions on a GB300 (152 SMs).
    /// Up to half the number of SMs would bring 2% more nodes in endgames, but cost 2% in middlegames, because the batches
    /// of 96 visits at the end of a move would then be included.
    /// </summary>
    public int SmallRunSize => numSMs / 4;

    /// <summary>
    /// Part of the device's L2 cache which is reserved for the intermediate results of the runs, or 0.
    ///
    /// Normally the cache keeps only a part of what the kernels write. On a DGX Spark, everything beyond about 8 of its 24 MB went to
    /// the slow memory again and again, although it was overwritten soon after. In a reserved part these data stay in the cache: this
    /// made the runs 14 to 21% faster there, and 2 to 4% on a RTX PRO 2000, which has twice as much cache per SM.
    /// </summary>
    public long ReservedCacheBytes { get; private set; }

    /// <summary>
    /// Size of the weights on the device.
    /// </summary>
    public long WeightBytes => plan.Constants.Sum(c => c.Bytes);

    readonly int device;
    readonly int numSMs;
    readonly int architecture;
    readonly bool useGraphs;
    readonly CNETPlan plan;
    readonly CNETExpressions expressions = new();
    readonly IntPtr context;
    readonly IntPtr computeStream, uploadStream, downloadStream;
    readonly Slot[] slots = new Slot[NUM_SLOTS];

    // For the life of the engine
    readonly Dictionary<string, IntPtr> modules = new();
    readonly Dictionary<string, (CNETPlan.Kernel Kernel, IntPtr Function)> kernels = new();
    readonly ulong constants;

    // For the present choice of the run size
    readonly Dictionary<string, ulong> buffers = new();
    ulong windowAddress; // data which are kept in the reserved part of the L2 cache
    long windowBytes;
    readonly List<ulong> runAllocations = new();
    readonly List<IntPtr> argumentBlocks = new();

    // Memory of the caller from which the device copies inputs directly (null if none), see SetInputBuffer.
    byte[] inputBuffer;
    bool mustUnregisterInputBuffer;

    bool isDisposed;


    /// <summary>
    /// Constructor.
    /// </summary>
    /// <param name="file">the net</param>
    /// <param name="gpuID">CUDA device index</param>
    /// <param name="useGraphs">if the kernels of a run are launched as one CUDA graph</param>
    public CNETEngine(CNETFile file, int gpuID, bool useGraphs = true)
    {
      device = Device(gpuID);
      DeviceName = CNETDriver.DeviceName(device);
      numSMs = DeviceAttribute(device, NUM_SMS);
      int capability = DeviceAttribute(device, CAPABILITY_MAJOR) * 10 + DeviceAttribute(device, CAPABILITY_MINOR);
      architecture = file.ArchitectureFor(capability)
        ?? throw new Exception($"{file.FileName} has no kernels for {DeviceName} (compute capability {CNETFile.Describe(capability)}), only for {file.ArchitecturesDescription}.");

      this.useGraphs = useGraphs;
      Input = file.Input;
      Outputs = file.Outputs;
      plan = file.Plan(architecture);

      ReservedCacheBytes = BytesToReserve(device, capability);
      if (ReservedCacheBytes > 0 && (context = RetainContextWithReservedCache(device, ReservedCacheBytes)) == 0)
      {
        ReservedCacheBytes = 0;
        Console.Error.WriteLine($"[CNET]: the driver does not reserve a part of the L2 cache of {DeviceName}, the net will be somewhat slower.");
      }
      if (context == 0)
      {
        context = RetainPrimaryContext(device);
      }
      Interlocked.Increment(ref numEngines);
      try
      {
        using ContextScope scope = new(context);
        computeStream = CreateStream();
        uploadStream = CreateStream();
        downloadStream = CreateStream();
        for (int i = 0; i < NUM_SLOTS; i++)
        {
          slots[i] = new Slot() { Uploaded = CreateEvent(), Computed = CreateEvent(), DoneSpinning = CreateEvent(), DoneSleeping = CreateEvent(sleepWhileWaiting: true) };
          slots[i].Done = slots[i].DoneSpinning;
        }

        foreach (CNETPlan.Kernel kernel in plan.Kernels)
        {
          if (!modules.TryGetValue(kernel.Module, out IntPtr module))
          {
            modules[kernel.Module] = module = LoadModule(file.Module(architecture, kernel.Module), kernel.Module);
          }
          kernels[kernel.Name] = (kernel, GetFunction(module, kernel.Function, kernel.SharedBytes));
        }

        constants = Allocate(plan.Constants.Sum(c => c.Bytes));
        LoadConstants(file);
        ChooseRunSize(file.Checksum);
      }
      catch
      {
        Dispose();
        throw;
      }
    }


    /// <summary>
    /// How much of the L2 cache is reserved: two thirds (with half of it to three quarters the speed is nearly the same), but only on
    /// the kinds of devices on which every net was faster with it, DGX Spark and RTX PRO 2000. Their memory is slow. Elsewhere the
    /// other data miss the room in the cache: a GB300 was 15 to 25% slower, and a RTX PRO 6000 2% faster with a net 256 wide,
    /// but 3% slower with one 512 wide.
    /// </summary>
    static long BytesToReserve(int device, int capability)
    {
      const int CAPABILITY_SPARK = 121, CAPABILITY_BLACKWELL = 120, MAX_BUS_BITS = 128;

      bool isFaster = capability == CAPABILITY_SPARK || (capability == CAPABILITY_BLACKWELL && DeviceAttribute(device, MEMORY_BUS_BITS) <= MAX_BUS_BITS);
      return !isFaster || Environment.GetEnvironmentVariable(RESERVED_CACHE_VARIABLE) == "0"
        ? 0
        : Math.Min(DeviceAttribute(device, MAX_PERSISTING_L2_BYTES), DeviceAttribute(device, L2_BYTES) * 2L / 3);
    }


    void LoadConstants(CNETFile file)
    {
      const int MAX_PIECE_BYTES = 16 * 1024 * 1024;

      byte[] piece = new byte[MAX_PIECE_BYTES];
      ulong address = constants;
      foreach ((long offset, long bytes) in plan.Constants)
      {
        for (long done = 0; done < bytes; done += piece.Length)
        {
          Span<byte> part = piece.AsSpan(0, (int)Math.Min(piece.Length, bytes - done));
          file.Read(offset + done, part);
          CopyToDevice<byte>(address, part);
          address += (ulong)part.Length;
        }
      }
    }


    #region Runs

    /// <summary>
    /// Number of positions which are actually computed in a run of numPositions.
    /// </summary>
    public int RunSize(int numPositions)
      => Math.Min(MaxRunSize, numPositions <= 2 ? 2 : numPositions <= 4 ? 4 : (numPositions + RUN_SIZE_MULTIPLE - 1) / RUN_SIZE_MULTIPLE * RUN_SIZE_MULTIPLE);

    /// <summary>
    /// Number of elements which an output takes up in the results of a run of this size.
    /// </summary>
    public static int NumElements(int runSize, int sizePerPosition) => (runSize * sizePerPosition + OUTPUT_ALIGNMENT - 1) / OUTPUT_ALIGNMENT * OUTPUT_ALIGNMENT;

    /// <summary>
    /// Number of FP16 elements which a run of this size returns.
    /// </summary>
    public int NumOutputElements(int runSize) => Outputs.Sum(o => NumElements(runSize, o.Size));


    /// <summary>
    /// Announces an array which inputs will be part of. The device then copies them from there by itself.
    /// (Inputs which are not in this array, and all if the platform does not support this, are first copied to memory from which it can.)
    /// No run may be in progress.
    /// </summary>
    /// <param name="buffer">array allocated as pinned, or null</param>
    /// <param name="numBytes">size of the part of the array which will be used</param>
    /// <param name="isRegistered">if another engine has already registered this part (see TryRegisterPinned)</param>
    /// <returns>if the device will copy from the array</returns>
    public bool SetInputBuffer(byte[] buffer, int numBytes, bool isRegistered)
    {
      using ContextScope scope = new(context);
      if (mustUnregisterInputBuffer)
      {
        UnregisterPinned(Marshal.UnsafeAddrOfPinnedArrayElement(inputBuffer, 0));
      }
      mustUnregisterInputBuffer = buffer != null && !isRegistered && TryRegisterPinned(Marshal.UnsafeAddrOfPinnedArrayElement(buffer, 0), numBytes);
      inputBuffer = isRegistered || mustUnregisterInputBuffer ? buffer : null;
      return inputBuffer != null;
    }


    /// <summary>
    /// Starts the transfer of the input of a run to the device. The input must not be changed until the run is complete.
    /// The previous run of the slot must be complete.
    /// </summary>
    public void Upload(int slot, ReadOnlySpan<byte> input)
    {
      Slot s = slots[slot];
      IntPtr source;
      if (inputBuffer != null && inputBuffer.AsSpan().Overlaps(input, out int offset))
      {
        source = Marshal.UnsafeAddrOfPinnedArrayElement(inputBuffer, offset);
      }
      else
      {
        source = s.PinnedInput;
        input.CopyTo(new Span<byte>((void*)source, MaxRunSize * Input.Size));
      }

      using ContextScope scope = new(context);
      CopyToDeviceAsync(s.Input, source, input.Length, uploadStream);
      RecordEvent(s.Uploaded, uploadStream);
    }


    /// <summary>
    /// Queues the run of a slot whose input was uploaded, and the transfer of its results to the host.
    /// </summary>
    public void Launch(int slot, int numPositions)
    {
      Slot s = slots[slot];
      int runSize = RunSize(numPositions);

      using ContextScope scope = new(context);
      StreamWaitForEvent(computeStream, s.Uploaded);
      LaunchKernels(s, runSize);
      RecordEvent(s.Computed, computeStream);

      // On a stream of its own, so that the next run need not wait for this transfer.
      StreamWaitForEvent(downloadStream, s.Computed);
      CopyToHostAsync(s.PinnedOutput, s.Output, NumOutputElements(runSize) * 2L, downloadStream);
      s.Done = Volatile.Read(ref numEngines) <= MAX_ENGINES_SPINNING ? s.DoneSpinning : s.DoneSleeping;
      RecordEvent(s.Done, downloadStream);
    }


    /// <summary>
    /// Waits until the results of a launched run are in the slot's Output.
    /// </summary>
    public void Wait(int slot)
    {
      using ContextScope scope = new(context);
      SynchronizeEvent(slots[slot].Done);
    }


    /// <summary>
    /// The results of the last run of the slot, see Outputs. Valid until the slot is launched again.
    /// </summary>
    public IntPtr Output(int slot) => slots[slot].PinnedOutput;


    void LaunchKernels(Slot slot, int runSize)
    {
      if (!slot.Launches.TryGetValue(runSize, out CNETLaunch[] launches))
      {
        slot.Launches[runSize] = launches = MakeLaunches(slot, runSize);
      }

      if (useGraphs)
      {
        // Made when it is needed for the first time, which takes about a millisecond.
        // 4 to 10% faster than single launches, and this thread is free again at once.
        if (!slot.Graphs.TryGetValue(runSize, out IntPtr graph))
        {
          slot.Graphs[runSize] = graph = CreateGraph(launches, windowAddress, windowBytes);
        }
        if (graph != 0)
        {
          LaunchGraph(graph, computeStream);
          return;
        }
      }

      foreach (ref readonly CNETLaunch launch in launches.AsSpan())
      {
        LaunchKernel(launch, computeStream);
      }
    }


    /// <summary>
    /// The launches of the plan for a run of n positions with input and results in this slot. A launch with 0 blocks
    /// is left out: this way a plan can use other kernels for small runs than for large ones.
    /// </summary>
    CNETLaunch[] MakeLaunches(Slot slot, int n)
    {
      buffers[INPUT] = slot.Input;
      ulong output = slot.Output;
      foreach ((string name, int size) in Outputs)
      {
        buffers[name] = output;
        output += (ulong)NumElements(n, size) * 2;
      }

      expressions["n"] = n;
      foreach ((string name, string value) in plan.Variables)
      {
        expressions[name] = expressions.Evaluate(value);
      }
      return plan.Launches.Select(MakeLaunch).Where(l => l.GridX > 0 && l.GridY > 0).ToArray();
    }


    /// <summary>
    /// One launch. The arguments are stored in unmanaged memory as an array of pointers to the values, as the driver wants them.
    /// </summary>
    CNETLaunch MakeLaunch(CNETPlan.Launch launch)
    {
      (CNETPlan.Kernel kernel, IntPtr function) = kernels[launch.Kernel];
      int n = launch.Arguments.Length;
      IntPtr block = Marshal.AllocHGlobal(Math.Max(n, 1) * 16);
      argumentBlocks.Add(block);
      void** pointers = (void**)block;
      long* values = (long*)(block + n * 8);
      for (int i = 0; i < n; i++)
      {
        (float number, string buffer, string expression) = launch.Arguments[i];
        pointers[i] = values + i;
        values[i] = expression == null ? BitConverter.SingleToInt32Bits(number)
                  : expressions.Evaluate(expression) + (buffer == null ? 0 : (long)buffers[buffer]);
      }
      return new CNETLaunch(kernel.Name, function, (uint)expressions.Evaluate(launch.X), (uint)expressions.Evaluate(launch.Y),
                            (uint)kernel.Threads, (uint)kernel.SharedBytes, block);
    }

    #endregion


    #region Memory

    /// <summary>
    /// Sets the largest run size and the variable c of the plan. Buffers and launches are made anew.
    /// </summary>
    void Configure(int maxRunSize, long c)
    {
      FreeRunBuffers();

      MaxRunSize = maxRunSize;
      expressions["N"] = maxRunSize;
      expressions["c"] = c;

      buffers[CONSTANTS] = constants;
      if (ReservedCacheBytes > 0)
      {
        AllocateInWindow();
      }
      else
      {
        foreach ((string name, string bytes) in plan.Buffers)
        {
          buffers[name] = AllocateForRuns(expressions.Evaluate(bytes));
        }
      }
      foreach (Slot slot in slots)
      {
        long inputBytes = (long)maxRunSize * Input.Size;
        long outputBytes = NumOutputElements(maxRunSize) * 2L;
        slot.Input = AllocateForRuns(inputBytes);
        slot.Output = AllocateForRuns(outputBytes);
        slot.PinnedInput = AllocatePinned(inputBytes);
        slot.PinnedOutput = AllocatePinned(outputBytes);
      }
    }


    /// <summary>
    /// Allocates the buffers in one piece of memory, so that one window covers them, and their data are kept in the reserved part of
    /// the L2 cache. On a large device the window may be too small for all. Therefore those which hardly any kernel uses come last,
    /// and before them the largest one, of which most runs use only the beginning.
    /// </summary>
    void AllocateInWindow()
    {
      const int ALIGNMENT = 4096;

      bool IsRarelyUsed(string buffer) => plan.Launches.Count(l => l.Arguments.Any(a => a.Buffer == buffer)) < plan.Launches.Length / 10;
      (string Name, long Bytes)[] sizes = plan.Buffers.Select(b => (b.Name, Bytes: (expressions.Evaluate(b.Bytes) + EXTRA_BYTES + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT))
                                                      .OrderBy(b => IsRarelyUsed(b.Name)).ThenBy(b => b.Bytes).ToArray();
      long totalBytes = sizes.Sum(b => b.Bytes);
      windowAddress = AllocateForRuns(totalBytes);
      windowBytes = Math.Min(totalBytes, DeviceAttribute(device, MAX_WINDOW_BYTES));

      ulong address = windowAddress;
      foreach ((string name, long bytes) in sizes)
      {
        buffers[name] = address;
        address += (ulong)bytes;
      }

      // For single launches; the graphs have their own.
      if (!SetWindow(computeStream, windowAddress, windowBytes))
      {
        windowBytes = ReservedCacheBytes = 0;
      }
    }


    /// <summary>
    /// Kernels may read a little beyond the end of an array.
    /// </summary>
    const int EXTRA_BYTES = 256;

    ulong AllocateForRuns(long bytes)
    {
      ulong address = Allocate(bytes + EXTRA_BYTES);
      runAllocations.Add(address);
      return address;
    }


    void FreeRunBuffers()
    {
      SynchronizeBeforeFreeing(uploadStream);
      SynchronizeBeforeFreeing(computeStream);
      SynchronizeBeforeFreeing(downloadStream);
      foreach (Slot slot in slots.Where(s => s != null))
      {
        foreach (IntPtr graph in slot.Graphs.Values.Where(g => g != 0))
        {
          DestroyGraph(graph);
        }
        slot.Graphs.Clear();
        slot.Launches.Clear();
        FreePinned(slot.PinnedInput);
        FreePinned(slot.PinnedOutput);
        slot.PinnedInput = slot.PinnedOutput = 0;
      }
      foreach (ulong address in runAllocations)
      {
        Free(address);
      }
      runAllocations.Clear();
      buffers.Clear();
      foreach (IntPtr block in argumentBlocks)
      {
        Marshal.FreeHGlobal(block);
      }
      argumentBlocks.Clear();
    }


    /// <summary>
    /// Shuts down the engine and frees its memory. (Also called if the constructor fails, when part of it may not exist yet.)
    /// Throws no exception, not even after an error on the device, so that others can be shut down as well.
    /// </summary>
    public void Dispose()
    {
      if (isDisposed)
      {
        return;
      }
      isDisposed = true;
      Interlocked.Decrement(ref numEngines);
      try
      {
        using ContextScope scope = new(context);
        FreeAll();
      }
      catch (Exception e)
      {
        Console.Error.WriteLine($"[CNET]: error while shutting down an engine on {DeviceName}: {e.Message}");
      }
      finally
      {
        ReleaseContext(device, context);
      }
    }


    void FreeAll()
    {
      if (uploadStream != 0 && computeStream != 0 && downloadStream != 0)
      {
        FreeRunBuffers();
      }
      SetInputBuffer(null, 0, false);
      if (constants != 0)
      {
        Free(constants);
      }
      foreach (IntPtr module in modules.Values)
      {
        UnloadModule(module);
      }
      foreach (Slot slot in slots.Where(s => s != null))
      {
        DestroyEvent(slot.Uploaded);
        DestroyEvent(slot.Computed);
        DestroyEvent(slot.DoneSpinning);
        DestroyEvent(slot.DoneSleeping);
      }
      foreach (IntPtr stream in new[] { computeStream, uploadStream, downloadStream }.Where(s => s != 0))
      {
        DestroyStream(stream);
      }
    }

    #endregion


    #region Run size

    /// <summary>
    /// The choices which were made in this process, by content of the file and device.
    /// </summary>
    static readonly ConcurrentDictionary<(string, int), (int RunSize, long C)> choicesMade = new();


    /// <summary>
    /// Chooses the fastest of the plan's choices (size of the runs, division of the kernels) by timing. What is best depends on the
    /// caches and the memory of the device: two positions per SM were 9% slower than one on a DGX Spark, and 10% faster on an H100.
    /// The results do not depend on it.
    ///
    /// An engine is often created while others already compute on the same device, which disturbs the timing. Therefore the choice of
    /// the first engine holds for all later ones with the same file, and smaller runs must be faster in every round.
    /// </summary>
    void ChooseRunSize(string checksum)
    {
      const int ROUNDS = 5;
      const double WARMUP_SECONDS = 0.1;
      const double SMALL_RUN_PENALTY = 1.02; // if they are almost equal, larger runs are better because the host has less to do

      expressions["S"] = numSMs;
      expressions["L2"] = DeviceAttribute(device, L2_BYTES);
      (int RunSize, long C)[] choices = plan.Choices.Select(c => ((int)expressions.Evaluate(c.RunSize), c.C)).ToArray();
      int largest = choices.Max(c => c.RunSize);

      if (checksum != null && choicesMade.TryGetValue((checksum, device), out (int RunSize, long C) made) && choices.Contains(made))
      {
        Configure(made.RunSize, made.C);
        return;
      }

      // Computes about as many positions as two of the largest runs have, and returns their exact number.
      int Compute()
      {
        int numRuns = (int)Math.Round(2.0 * largest / MaxRunSize);
        for (int i = 0; i < numRuns; i++)
        {
          LaunchKernels(slots[0], MaxRunSize);
        }
        Synchronize(computeStream);
        return numRuns * MaxRunSize;
      }

      // Until the device has reached its working clock
      Configure(largest, choices.First(c => c.RunSize == largest).C);
      for (long start = Stopwatch.GetTimestamp(); choices.Length > 1 && Stopwatch.GetElapsedTime(start).TotalSeconds < WARMUP_SECONDS;)
      {
        Compute();
      }

      // In turns, because otherwise the first one would profit from a cool device which is not at its power limit yet.
      double[][] secondsPerPosition = choices.Select(_ => new double[ROUNDS]).ToArray();
      for (int round = 0; round < ROUNDS && choices.Length > 1; round++)
      {
        for (int i = 0; i < choices.Length; i++)
        {
          Configure(choices[i].RunSize, choices[i].C);
          Compute();
          long start = Stopwatch.GetTimestamp();
          int positions = Compute() + Compute();
          secondsPerPosition[i][round] = Stopwatch.GetElapsedTime(start).TotalSeconds / positions;
        }
      }

      // The fastest round counts, because other programs may use the device at the same time.
      int best = Enumerable.Range(0, choices.Length).Where(i => choices[i].RunSize == largest).MinBy(i => secondsPerPosition[i].Min());
      int[] faster = Enumerable.Range(0, choices.Length).Where(i => choices[i].RunSize < largest
        && Enumerable.Range(0, ROUNDS).All(r => secondsPerPosition[i][r] * SMALL_RUN_PENALTY < secondsPerPosition[best][r])).ToArray();
      if (faster.Length > 0)
      {
        best = faster.MinBy(i => secondsPerPosition[i].Min());
      }

      Configure(choices[best].RunSize, choices[best].C);
      if (checksum != null)
      {
        choicesMade[(checksum, device)] = choices[best];
      }
    }

    #endregion


    /// <summary>
    /// Description of the engine.
    /// </summary>
    public override string ToString() => $"<CNETEngine on {DeviceName}, kernels for {CNETFile.Describe(architecture)}, runs of up to {MaxRunSize} positions>";
  }
}
