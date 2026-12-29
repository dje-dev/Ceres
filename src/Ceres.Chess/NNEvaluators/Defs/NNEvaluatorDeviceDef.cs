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
using System.Text.Json.Serialization;

#endregion

namespace Ceres.Chess.NNEvaluators.Defs
{
  public enum NNDeviceType { CPU, GPU, RemoteServer };

  /// <summary>
  /// Defines a device used for NN evaluation.
  /// </summary>
  [Serializable]
  public record NNEvaluatorDeviceDef
  {
    /// <summary>
    /// Type of device (e.g. CPU or GPU).
    /// </summary>
    public readonly NNDeviceType Type;

    /// <summary>
    /// Index of the device.
    /// </summary>
    public int DeviceIndex;

    /// <summary>
    /// Optional arbitrary string which indicates a requested engine type (execution engine).
    /// </summary>
    public string OverrideEngineType;

    /// <summary>
    /// If evaluations on this device should be done with low priority.
    /// </summary>
    public bool LowPriority = false;

    /// <summary>
    /// An optional directive indicating the maximum batch size to be sent to the device.
    /// </summary>
    public int? MaxBatchSize;

    /// <summary>
    /// An optional directive indicating an optimal batch size to be sent to the device.
    /// </summary>
    public int? OptimalBatchSize;

    /// <summary>
    /// Optionally a list of optimal batch size partitions.
    /// </summary>
    public List<(int batchSize, int[] partitionBatchSizes)> PredefinedOptimalBatchPartitions;

    /// <summary>
    /// If non-null, the hostname of a remote NN evaluation server.
    /// When set, evaluation is performed remotely via TCP.
    /// </summary>
    public string RemoteHost;

    /// <summary>
    /// TCP port of the remote NN evaluation server (default 50055).
    /// </summary>
    public int RemotePort = 50055;

    /// <summary>
    /// Index of the device group (from a "+"-joined device specification such as
    /// "GPU:0#TensorRTNative+GPU:0,1#TensorRTNative@HOP"), or -1 if not part of a group specification.
    /// Each group becomes one sub-evaluator of a balanced split (one connection per remote host).
    /// </summary>
    public int GroupIndex = -1;

    /// <summary>
    /// Index of the concurrent stream (e.g. a tournament game thread or suite worker) using this device
    /// when several streams are deliberately placed on the same device(s) (see NNDeviceSlots, "*N" syntax).
    ///
    /// Only meaningful for remote devices: the index is sent in the handshake and made part of the
    /// server's evaluator cache key so that each stream gets its own evaluator instance on the server
    /// (matching local behavior, where each stream builds its own evaluator).
    /// </summary>
    public int StreamIndex = 0;

    /// <summary>
    /// If the device uses the engine CNET, which has net files of its own instead of ONNX files.
    /// </summary>
    internal bool IsCNET => CNET.NNEvaluatorCNET.ENGINE_TYPE.Equals(OverrideEngineType, StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// If DeviceIndex is not the number of a device but a number of threads
    /// (engine CNET on the processor, such as "CPU:16#CNET").
    /// </summary>
    internal bool DeviceIndexIsNumThreads => Type == NNDeviceType.CPU && IsCNET;


    /// <summary>
    /// Constructor.
    /// </summary>
    /// <param name="type"></param>
    /// <param name="deviceIndex"></param>
    /// <param name="lowPriority"></param>
    /// <param name="maxBatchSize"></param>
    /// <param name="optimalBatchSize"></param>
    /// <param name="overrideEngineType"></param>
    /// <param name="predefinedOptimalBatchPartitions"></param>
    public NNEvaluatorDeviceDef(NNDeviceType type,
                                int deviceIndex,
                                bool lowPriority = false,
                                int? maxBatchSize = null,
                                int? optimalBatchSize = null,
                                string overrideEngineType = null,
                                List<(int batchSize, int[] partitionBatchSizes)> predefinedOptimalBatchPartitions = null)
    {
      Type = type;
      DeviceIndex = deviceIndex;
      LowPriority = lowPriority;
      MaxBatchSize = maxBatchSize;
      OptimalBatchSize = optimalBatchSize;
      OverrideEngineType = overrideEngineType;
      PredefinedOptimalBatchPartitions = predefinedOptimalBatchPartitions;

      if (MaxBatchSize is not null && OptimalBatchSize is null)
      {
        OptimalBatchSize = maxBatchSize;
      }
    }


    /// <summary>
    /// Default constructor for deserialization.
    /// </summary>
    [JsonConstructor]
    NNEvaluatorDeviceDef()
    {
    }


    public static (NNEvaluatorDeviceDef, float)[] DevicesInRange(NNDeviceType type, int minDeviceIndex, int maxDeviceIndex)
    {
      int numDevices = maxDeviceIndex - minDeviceIndex + 1;
      (NNEvaluatorDeviceDef, float)[] ret = new (NNEvaluatorDeviceDef, float)[numDevices];
      for (int i = minDeviceIndex; i <= maxDeviceIndex; i++)
      {
        ret[i - minDeviceIndex] = (new NNEvaluatorDeviceDef(type, i), 1.0f / numDevices);
      }
      return ret;
    }


    /// <summary>
    /// Returns string representation.
    /// </summary>
    /// <returns></returns>
    public override string ToString()
    {
      string maxStr = MaxBatchSize.HasValue ? $" Max={MaxBatchSize}" : "";
      string optimalStr = OptimalBatchSize.HasValue ? $" Optimal={OptimalBatchSize}" : "";
      string remoteStr = RemoteHost != null ? $" @{RemoteHost}/{RemotePort}{(StreamIndex != 0 ? "/" + StreamIndex : "")}" : "";
      string groupStr = GroupIndex >= 0 ? $" Group={GroupIndex}" : "";
      return $"<NNEvaluatorDeviceDef {Type} #{DeviceIndex} {OverrideEngineType} {(LowPriority ? "Low Priority" : "")}{maxStr}{remoteStr}{groupStr}>";
    }

  }
}
