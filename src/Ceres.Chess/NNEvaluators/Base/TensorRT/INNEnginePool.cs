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

#endregion

namespace Ceres.Chess.NNEvaluators.TensorRT;

/// <summary>
/// What NNEvaluatorTensorRT needs to know of the engine(s) which run its batches. The evaluator prepares the input and
/// interprets the results (temperatures, combination of the heads, policies), whichever engine it is:
///   - MultiGPUEnginePool: TensorRT engines on one or several GPUs
///   - CNETEnginePool: CUDA kernels made for one kind of Ceres net, without TensorRT
/// </summary>
public interface INNEnginePool : IDisposable
{
  /// <summary>
  /// Number of input elements per position.
  /// </summary>
  int InputElementsPerPosition { get; }

  /// <summary>
  /// Number of output elements per position, all tensors together.
  /// </summary>
  int OutputElementsPerPosition { get; }

  /// <summary>
  /// Largest number of output elements which a handler can receive at once (including the alignment of the tensors).
  /// </summary>
  long MaxTotalOutputSize { get; }

  /// <summary>
  /// Largest batch which is computed at once. Larger ones are split.
  /// </summary>
  int MaxEngineBatchSize { get; }

  /// <summary>
  /// If the input consists of bytes (rather than FP16 numbers).
  /// </summary>
  bool UseByteInputs { get; }

  /// <summary>
  /// The output tensors, with sizes for a batch of MaxEngineBatchSize.
  /// </summary>
  OutputTensorInfo[] GetOutputTensorInfo();

  /// <summary>
  /// Name of an input tensor.
  /// </summary>
  string GetInputName(int index);

  /// <summary>
  /// Number of position slots which are actually computed for a batch of this size, including padding.
  /// </summary>
  int PaddedBatchCapacity(int totalPositions);

  /// <summary>
  /// Batches of up to this number of positions need not wait until the batch of another evaluator on the same device is complete
  /// (see NNEvaluator.DeviceExclusiveExecutionLock), because the device computes both in hardly more time than one of them. 0: all have to wait.
  /// </summary>
  int MaxPositionsWithoutWaiting => 0;

  /// <summary>
  /// Called when the evaluator has allocated the array (as pinned) in whose first numBytes bytes it will pass
  /// inputs consisting of bytes. The engine may then have the device read from it directly. No batch is in progress.
  /// </summary>
  void SetInputBuffer(byte[] buffer, int numBytes) { }

  void Process(Half[] input, Half[] output, int totalPositions);
  void ProcessBytes(byte[] input, Half[] output, int totalPositions);

  /// <summary>
  /// Evaluates a batch and calls the handler with the results of each part of it.
  /// </summary>
  void ProcessWithHandler(Half[] input, int totalPositions, SubBatchOutputHandler handler);
  void ProcessWithHandlerDirect(int totalPositions, Action<Memory<Half>> fillInput, SubBatchOutputHandler handler, Half[] fallbackBuffer);
  void ProcessBytesWithHandler(byte[] input, int totalPositions, SubBatchOutputHandler handler);

  /// <summary>
  /// The same in three steps, for devices which are shared by evaluators (see DeviceExecutionGate): upload the input,
  /// launch (possibly from another thread), and complete. Returns false if the batch has to be processed in the ordinary way.
  /// </summary>
  bool TryPrepare<TInput>(TInput[] input, int totalPositions) where TInput : unmanaged;
  void LaunchPrepared();

  /// <param name="deviceDone">called when the work on the device is complete, possibly before the last results are handled</param>
  void CompletePrepared<TInput>(TInput[] input, SubBatchOutputHandler handler, Action deviceDone) where TInput : unmanaged;
}
