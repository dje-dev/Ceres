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
using System.Diagnostics;
using System.Threading;

using Ceres.Base.DataTypes;
using Ceres.Chess.EncodedPositions;
using Ceres.Chess.LC0.Batches;
using Ceres.Chess.MoveGen;
using Ceres.Chess.NetEvaluation.Batch;

#endregion

namespace Ceres.Chess.NNEvaluators
{
  /// <summary>
  /// Part of NNEvaluatorPooled implementing the dispatch modes in which the composition of a batch is
  /// decided by an evaluator at the moment it is ready to run it (rather than in advance by a timer).
  ///
  /// The timed mode closes a batch when a threshold or delay is reached, even if the device is still busy.
  /// Closed batches then wait in a queue at their (small) size while the device could
  /// have run all of them together. Here requests instead stay in one common queue, and
  /// each evaluator (having its own thread) takes as many as fit whenever it becomes free.
  /// Batches therefore grow by themselves under load, no delay needs to be tuned, and with (at least)
  /// two evaluators the inputs of the next batch are prepared while the prior batch is running.
  /// </summary>
  public partial class NNEvaluatorPooled
  {
    /// <summary>
    /// Determines what causes a pooled batch to be dispatched.
    /// </summary>
    public enum DispatchModeType
    {
      /// <summary>
      /// When a threshold number of positions or a maximum delay is reached.
      /// </summary>
      Timed,

      /// <summary>
      /// When an evaluator is free and either a full batch is pending or the device would otherwise be idle.
      /// </summary>
      DeviceDriven,

      /// <summary>
      /// When all participants (see AddParticipant) are waiting for an evaluation.
      /// </summary>
      LockStep
    }


    /// <summary>
    /// Mode and full batch size used for evaluators built via the factory (see DefaultBatchSizeThreshold).
    /// </summary>
    public static DispatchModeType DefaultDispatchMode = DispatchModeType.Timed;
    public static int DefaultFullBatchSize = 256;

    public readonly DispatchModeType DispatchMode;

    /// <summary>
    /// Size of batches which are run whenever sufficiently many positions are pending. Should be the smallest size at which
    /// the device reaches (almost) its full throughput, because larger batches only increase the latency of all searches.
    /// </summary>
    public readonly int FullBatchSize;

    /// <summary>
    /// Statistics (not available in timed mode).
    /// </summary>
    public readonly PooledStatistics Statistics = new();


    /// <summary>
    /// Request by one search thread.
    /// </summary>
    sealed class Request
    {
      internal EncodedPositionBatchFlat Positions;
      internal long EnqueueTimestamp;
      internal PositionEvaluationBatch Result;
      internal Exception Exception;

      // The latency of an evaluation is typically milliseconds, therefore do not spin.
      internal readonly ManualResetEventSlim Done = new(false, 0);

      // Buffers for results (reused, see EvaluateIntoBuffers).
      internal CompressedPolicyVector[] Policies = [];
      internal FP16[][] Values = new FP16[9][];
    }

    [ThreadStatic] static Request requestThisThread;

    readonly List<Request> pendingRequests = new();
    int numPendingPositions;

    /// <summary>
    /// Device used by each of the evaluators, and for each device the number of evaluators currently active.
    /// </summary>
    int[] deviceOfEvaluator;
    int[] numActiveOnDevice;
    int numActiveEvaluators;

    int numParticipants;
    int numToReleaseLockStep;
    bool queuedModeShutdown;
    readonly List<Thread> queuedModeThreads = new();


    void StartQueuedMode(int[] deviceIndices)
    {
      // Without information on devices assume that all evaluators share the same one.
      int[] distinctDevices = deviceIndices == null ? [0] : [.. new HashSet<int>(deviceIndices)];
      deviceOfEvaluator = new int[Evaluators.Length];
      for (int i = 0; i < Evaluators.Length; i++)
      {
        deviceOfEvaluator[i] = deviceIndices == null ? 0 : Array.IndexOf(distinctDevices, deviceIndices[i]);
      }
      numActiveOnDevice = new int[distinctDevices.Length];

      for (int i = 0; i < Evaluators.Length; i++)
      {
        int index = i;
        Thread thread = new(() => QueuedEvaluatorLoop(index)) { IsBackground = true, Name = $"PooledEvaluator{i}", Priority = ThreadPriority.AboveNormal };
        queuedModeThreads.Add(thread);
        thread.Start();
      }
    }


    /// <summary>
    /// Registers another participant (thread making requests), needed only in LockStep mode.
    /// </summary>
    public void AddParticipant()
    {
      lock (lockObj)
      {
        numParticipants++;
      }
    }


    /// <summary>
    /// Removes a participant.
    /// </summary>
    public void RemoveParticipant()
    {
      lock (lockObj)
      {
        numParticipants--;
        Monitor.PulseAll(lockObj);
      }
    }


    /// <summary>
    /// Enqueues the positions and waits until these have been evaluated.
    /// </summary>
    IPositionEvaluationBatch EvaluateQueued(IEncodedPositionBatchFlat positions)
    {
      Request request = requestThisThread ??= new Request();
      request.Positions = (EncodedPositionBatchFlat)positions;
      request.Result = null;
      request.Exception = null;
      request.Done.Reset();
      request.EnqueueTimestamp = Stopwatch.GetTimestamp();

      if (positions.NumPos > MaxBatchSize)
      {
        throw new ArgumentException($"Batch size {positions.NumPos} exceeds maximum {MaxBatchSize}");
      }

      lock (lockObj)
      {
        ObjectDisposedException.ThrowIf(queuedModeShutdown, this);
        pendingRequests.Add(request);
        numPendingPositions += positions.NumPos;
        WakeEvaluatorIfNeeded();
      }

      request.Done.Wait();
      request.Positions = null;

      return request.Exception == null ? request.Result
                                       : throw new Exception("Exception during pooled NN batch evaluation.", request.Exception);
    }


    /// <summary>
    /// Wakes evaluators if there is work to be started (caller holds lock).
    /// </summary>
    void WakeEvaluatorIfNeeded()
    {
      if (numActiveEvaluators == Evaluators.Length)
      {
        return;
      }

      for (int device = 0; device < numActiveOnDevice.Length; device++)
      {
        if (ShouldDispatch(device))
        {
          // If there are several devices it is not known which one the next waiting thread belongs to.
          if (numActiveOnDevice.Length == 1)
          {
            Monitor.Pulse(lockObj);
          }
          else
          {
            Monitor.PulseAll(lockObj);
          }
          return;
        }
      }
    }


    /// <summary>
    /// If an evaluator (which is free) of the specified device should now run a batch (caller holds lock).
    /// </summary>
    bool ShouldDispatch(int device)
    {
      if (pendingRequests.Count == 0)
      {
        return false;
      }

      if (DispatchMode == DispatchModeType.LockStep)
      {
        return numToReleaseLockStep > 0 || pendingRequests.Count >= numParticipants;
      }

      return numPendingPositions >= FullBatchSize || numActiveOnDevice[device] == 0;
    }


    /// <summary>
    /// Moves requests from the queue to the specified list (caller holds lock).
    /// </summary>
    void TakeRequests(List<Request> taken)
    {
      int limit = FullBatchSize;
      if (DispatchMode == DispatchModeType.LockStep)
      {
        limit = MaxBatchSize;
        if (numToReleaseLockStep == 0)
        {
          numToReleaseLockStep = pendingRequests.Count;
        }
      }

      // The oldest request is always taken, and then all others (in order) which still fit.
      int numTaken = 0;
      int numKept = 0;
      for (int i = 0; i < pendingRequests.Count; i++)
      {
        Request request = pendingRequests[i];
        int numPos = request.Positions.NumPos;
        if (taken.Count == 0 || numTaken + numPos <= limit)
        {
          taken.Add(request);
          numTaken += numPos;
        }
        else
        {
          pendingRequests[numKept++] = request;
        }
      }
      pendingRequests.RemoveRange(numKept, pendingRequests.Count - numKept);
      numPendingPositions -= numTaken;
      if (numToReleaseLockStep > 0)
      {
        numToReleaseLockStep -= taken.Count;
      }
    }


    /// <summary>
    /// Main loop of the thread associated with an evaluator.
    /// </summary>
    void QueuedEvaluatorLoop(int index)
    {
      NNEvaluator evaluator = Evaluators[index];
      int device = deviceOfEvaluator[index];
      List<Request> taken = new();
      EncodedPositionBatchFlat merged = null;

      while (true)
      {
        taken.Clear();
        lock (lockObj)
        {
          while (!queuedModeShutdown && !ShouldDispatch(device))
          {
            Monitor.Wait(lockObj);
          }

          if (queuedModeShutdown)
          {
            return;
          }

          TakeRequests(taken);
          Statistics.EvaluatorBecameActive(numActiveEvaluators++);
          numActiveOnDevice[device]++;
          WakeEvaluatorIfNeeded(); // Another evaluator can possibly also start.
        }

        try
        {
          Statistics.RecordBatch(taken.Count, SumPositions(taken), SumWaitTicks(taken));
          EncodedPositionBatchFlat batch = taken.Count == 1 ? taken[0].Positions : Merge(taken, ref merged);
          PositionEvaluationBatch result = (PositionEvaluationBatch)evaluator.EvaluateIntoBuffers(batch, RetrieveSupplementalResults);
          Distribute(result, taken);
          result.Dispose();
        }
        catch (Exception exc)
        {
          foreach (Request request in taken)
          {
            request.Exception = exc;
          }
        }

        lock (lockObj)
        {
          Statistics.EvaluatorBecameInactive(--numActiveEvaluators);
          numActiveOnDevice[device]--;
        }

        foreach (Request request in taken)
        {
          request.Done.Set();
        }
      }
    }


    static int SumPositions(List<Request> requests)
    {
      int sum = 0;
      foreach (Request request in requests)
      {
        sum += request.Positions.NumPos;
      }
      return sum;
    }


    static long SumWaitTicks(List<Request> requests)
    {
      long now = Stopwatch.GetTimestamp();
      long sum = 0;
      foreach (Request request in requests)
      {
        sum += now - request.EnqueueTimestamp;
      }
      return sum;
    }


    /// <summary>
    /// Copies all positions into one batch (which is reused, thus nothing is allocated).
    /// </summary>
    EncodedPositionBatchFlat Merge(List<Request> requests, ref EncodedPositionBatchFlat merged)
    {
      const int NUM_PLANES = EncodedPositionWithHistory.NUM_PLANES_TOTAL;

      // Representations of the inputs were already prepared by the requesting threads (see PrepareBatchInputs),
      // because this evaluator requires the same inputs as the underlying ones.
      bool usePlanes = InputsRequired.HasFlag(InputTypes.Boards);
      bool useCompact = !usePlanes || InputsRequired.HasFlag(InputTypes.CompactHistories);
      bool usePositions = InputsRequired.HasFlag(InputTypes.Positions);
      bool useHashes = InputsRequired.HasFlag(InputTypes.Hashes);
      bool useMoves = InputsRequired.HasFlag(InputTypes.Moves);
      bool useLastMovePlies = true;
      foreach (Request request in requests)
      {
        useLastMovePlies &= request.Positions.LastMovePlies != null;
      }

      int maxPos = MaxBatchSize;
      merged ??= new EncodedPositionBatchFlat(EncodedPositionType.PositionOnly, maxPos);
      if (usePlanes)
      {
        merged.PosPlaneBitmaps ??= new ulong[maxPos * NUM_PLANES];
        merged.PosPlaneValues ??= new byte[maxPos * NUM_PLANES];
      }
      merged.CompactHistories ??= useCompact ? new MGPositionHistoryCompact[maxPos] : null;
      merged.Positions ??= usePositions ? new MGPosition[maxPos] : null;
      merged.PositionHashes ??= useHashes ? new ulong[maxPos] : null;
      merged.Moves ??= useMoves ? new MGMoveList[maxPos] : null;
      merged.LastMovePlies = useLastMovePlies ? (merged.LastMovePlies ?? new byte[maxPos * 64]) : null;

      int next = 0;
      foreach (Request request in requests)
      {
        EncodedPositionBatchFlat source = request.Positions;
        int numPos = source.NumPos;
        if (usePlanes)
        {
          Array.Copy(source.PosPlaneBitmaps, 0, merged.PosPlaneBitmaps, next * NUM_PLANES, numPos * NUM_PLANES);
          Array.Copy(source.PosPlaneValues, 0, merged.PosPlaneValues, next * NUM_PLANES, numPos * NUM_PLANES);
        }
        if (useCompact)
        {
          Array.Copy(source.CompactHistories, 0, merged.CompactHistories, next, numPos);
        }
        if (usePositions)
        {
          Array.Copy(source.Positions, 0, merged.Positions, next, numPos);
        }
        if (useHashes)
        {
          Array.Copy(source.PositionHashes, 0, merged.PositionHashes, next, numPos);
        }
        if (useMoves)
        {
          Array.Copy(source.Moves, 0, merged.Moves, next, numPos);
        }
        if (useLastMovePlies)
        {
          Array.Copy(source.LastMovePlies, 0, merged.LastMovePlies, next * 64, numPos * 64);
        }
        next += numPos;
      }

      merged.NumPos = next;
      merged.TrainingType = EncodedPositionType.PositionOnly;
      merged.PlanesPopulated = usePlanes;
      merged.CompactHistoriesPopulated = useCompact;
      return merged;
    }


    /// <summary>
    /// Copies results to the buffers of the requests.
    /// </summary>
    static void Distribute(PositionEvaluationBatch all, List<Request> requests)
    {
      if (all.HasAction || all.HasState)
      {
        throw new NotImplementedException("Action and state not supported");
      }

      int next = 0;
      foreach (Request request in requests)
      {
        int numPos = request.Positions.NumPos;
        int start = next;

        Memory<FP16> Part(int slot, bool available, Memory<FP16> source)
        {
          if (!available || source.IsEmpty)
          {
            return default;
          }

          FP16[] buffer = request.Values[slot];
          if (buffer == null || buffer.Length < numPos)
          {
            buffer = request.Values[slot] = new FP16[Math.Max(numPos, 64)];
          }
          source.Span.Slice(start, numPos).CopyTo(buffer);
          return buffer.AsMemory(0, numPos);
        }

        if (request.Policies.Length < numPos)
        {
          request.Policies = new CompressedPolicyVector[Math.Max(numPos, 64)];
        }
        all.Policies.Span.Slice(start, numPos).CopyTo(request.Policies);

        request.Result = new PositionEvaluationBatch(all.IsWDL, all.HasM, all.HasUncertaintyV, all.HasUncertaintyP,
                                                     false, all.HasValueSecondary, false, numPos,
                                                     request.Policies.AsMemory(0, numPos), default,
                                                     Part(0, true, all.W), Part(1, all.IsWDL, all.L),
                                                     Part(2, all.HasValueSecondary, all.W2), Part(3, all.HasValueSecondary, all.L2),
                                                     Part(4, all.HasM, all.M),
                                                     Part(5, all.HasUncertaintyV, all.UncertaintyV), Part(6, all.HasUncertaintyP, all.UncertaintyP),
                                                     default, default, all.Stats,
                                                     Part(7, true, all.ExtraStat0), Part(8, true, all.ExtraStat1));
        next += numPos;
      }
    }


    /// <summary>
    /// Ends the threads of the evaluators. Batches in progress are completed first, because
    /// the underlying evaluators will be shut down next. Requests still waiting fail with an exception.
    /// </summary>
    void ShutdownQueuedMode()
    {
      lock (lockObj)
      {
        queuedModeShutdown = true;
        foreach (Request request in pendingRequests)
        {
          request.Exception = new ObjectDisposedException(nameof(NNEvaluatorPooled));
          request.Done.Set();
        }
        pendingRequests.Clear();
        numPendingPositions = 0;
        Monitor.PulseAll(lockObj);
      }

      foreach (Thread thread in queuedModeThreads)
      {
        thread.Join();
      }
      queuedModeThreads.Clear();
    }


    /// <summary>
    /// Statistics on dispatched batches. All members are updated infrequently (once per batch).
    /// </summary>
    public sealed class PooledStatistics
    {
      const int HISTOGRAM_BUCKET_SIZE = 32;

      readonly object lockObj = new();
      long lastTransitionTimestamp = Stopwatch.GetTimestamp();
      int numActive;

      public long NumBatches { get; private set; }
      public long NumRequests { get; private set; }
      public long NumPositions { get; private set; }
      public double SecondsWaitingInQueue { get; private set; }

      /// <summary>
      /// Time during which no evaluator / exactly one / more than one was active.
      /// </summary>
      public double SecondsIdle { get; private set; }
      public double SecondsOneActive { get; private set; }
      public double SecondsSeveralActive { get; private set; }

      /// <summary>
      /// Number of positions evaluated in batches of size [32 * i, 32 * (i + 1)).
      /// </summary>
      public readonly long[] PositionsByBatchSize = new long[2048 / HISTOGRAM_BUCKET_SIZE + 1];

      internal void RecordBatch(int numRequests, int numPositions, long waitTicks)
      {
        lock (lockObj)
        {
          NumBatches++;
          NumRequests += numRequests;
          NumPositions += numPositions;
          SecondsWaitingInQueue += waitTicks / (double)Stopwatch.Frequency;
          PositionsByBatchSize[Math.Min(numPositions / HISTOGRAM_BUCKET_SIZE, PositionsByBatchSize.Length - 1)] += numPositions;
        }
      }

      internal void EvaluatorBecameActive(int numPreviouslyActive) => Transition(numPreviouslyActive + 1);
      internal void EvaluatorBecameInactive(int numStillActive) => Transition(numStillActive);

      void Transition(int newNumActive)
      {
        lock (lockObj)
        {
          long now = Stopwatch.GetTimestamp();
          double seconds = (now - lastTransitionTimestamp) / (double)Stopwatch.Frequency;
          lastTransitionTimestamp = now;
          switch (numActive)
          {
            case 0: SecondsIdle += seconds; break;
            case 1: SecondsOneActive += seconds; break;
            default: SecondsSeveralActive += seconds; break;
          }
          numActive = newNumActive;
        }
      }

      public void Reset()
      {
        lock (lockObj)
        {
          NumBatches = NumRequests = NumPositions = 0;
          SecondsWaitingInQueue = SecondsIdle = SecondsOneActive = SecondsSeveralActive = 0;
          Array.Clear(PositionsByBatchSize);
          lastTransitionTimestamp = Stopwatch.GetTimestamp();
        }
      }

      public override string ToString()
      {
        double total = SecondsIdle + SecondsOneActive + SecondsSeveralActive;
        return $"batches {NumBatches:N0}, positions/batch {(double)NumPositions / Math.Max(1, NumBatches):F0}, requests/batch {(double)NumRequests / Math.Max(1, NumBatches):F1}, "
             + $"positions/request {(double)NumPositions / Math.Max(1, NumRequests):F1}, queue wait {1000 * SecondsWaitingInQueue / Math.Max(1, NumRequests):F2} ms, "
             + $"evaluators active none {100 * SecondsIdle / total:F1}% one {100 * SecondsOneActive / total:F1}% several {100 * SecondsSeveralActive / total:F1}%";
      }
    }
  }
}
