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
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Ceres.Chess.LC0.Batches;
using Ceres.Chess.LC0.NNFiles;
using Ceres.Chess.LC0.WeightsProtobuf;
using Ceres.Chess.NNBackends.ONNXRuntime;
using Ceres.Chess.NNEvaluators.Ceres;
using Ceres.Chess.NNEvaluators.Ceres.TPG;
using Ceres.Chess.NNEvaluators.CUDA;
using Ceres.Chess.NNEvaluators.Defs;
using Ceres.Chess.NNEvaluators.Fry;
using Ceres.Chess.NNEvaluators.LC0EX;
using Ceres.Chess.NNEvaluators.CNET;
using Ceres.Chess.NNEvaluators.TensorRT;
using Ceres.Chess.NNEvaluators.Remote;
using Ceres.Chess.NNFiles;
using Ceres.Chess.UserSettings;
using Chess.Ceres.NNEvaluators;
using Chess.Ceres.NNEvaluators.TensorRT;

#endregion

namespace Ceres.Chess.NNEvaluators
{
  /// <summary>
  /// Static factory methods facilitating construction of NNEvaluators,
  /// including building an NNEvaluator from an NNEvaluatorDef.
  /// </summary>
  public static class NNEvaluatorFactory
  {
    #region Installable evaluator factories

    /// <summary>
    /// Delegate type which constructs evaluator from specified definition.
    /// </summary>
    public delegate NNEvaluator CustomDelegate(string netID,
                                               int gpuID,
                                               NNEvaluator referenceEvaluator,
                                               object options,
                                               Dictionary<string, string> optionsDict);

    /// <summary>
    /// Custom factory method installable at runtime (COMBO_PHASED).
    /// </summary>
    public static CustomDelegate ComboPhasedFactory;

    /// <summary>
    /// Optional options object for use by combo phased custom factory.
    /// </summary>
    public static NNEvaluatorOptions CustomPhasedOptions;

    /// <summary>
    /// Custom factory method installable at runtime (CUSTOM1).
    /// </summary>
    public static CustomDelegate Custom1Factory;

    /// <summary>
    /// Optional options object for use by custom factory method (CUSTOM1). 
    /// </summary>
    public static NNEvaluatorOptions Custom1Options;

    /// <summary>
    /// Custom factory method installable at runtime (CUSTOM2).
    /// </summary>
    public static CustomDelegate Custom2Factory;

    /// <summary>
    /// Optional options object for use by custom factory method (CUSTOM2). 
    /// </summary>
    public static NNEvaluatorOptions Custom2Options;


    /// <summary>
    /// Delegate type of method that will construct an NNEvaluator which uses the Torchscript evaluator.
    /// </summary>
    /// <param name="fn"></param>
    /// <param name="gpuIndex"></param>
    /// <param name="options"></param>
    /// <param name="useBFloat"></param>
    /// <returns></returns>
    public delegate NNEvaluator BuildTorchscriptEvaluatorDelegate(string fn,
                                                                  int gpuIndex,
                                                                  NNEvaluatorOptionsCeres options,
                                                                  bool useBFloat = false);

    /// <summary>
    /// Public static installable method to construct Torchscript evaluator.
    /// The use of an installed method allows us to avoid adding the large TorchSharp NuGet package to the project.
    /// </summary>
    public static BuildTorchscriptEvaluatorDelegate BuildTorchscriptEvaluator = null;


    #endregion


    static Dictionary<object, (NNEvaluatorDef, NNEvaluator)> persistentEvaluators = new();

    internal static void DeletePersistent(NNEvaluator evaluator)
    {
      Debug.Assert(evaluator.IsPersistent);
      persistentEvaluators.Remove(evaluator.PersistentID);
    }


    /// <summary>
    /// Constructs an evaluator based on specified definition,
    /// optionally setting an associated (already initialized) 
    /// reference evaluator which shares the same weights.
    /// </summary>
    /// <param name="def"></param>
    /// <param name="referenceEvaluator"></param>
    /// <returns></returns>
    public static NNEvaluator BuildEvaluator(NNEvaluatorDef def, NNEvaluator referenceEvaluator = null)
    {
      string shortID = null;
      Dictionary<string, string> options = null;
      if (def.OptionsString != null)
      {
        options = new();

        // Parse key value pairs from options string (one or more key=value with semicolon separator).
        foreach (string option in def.OptionsString.Split(';'))
        {
          string[] parts = option.Split('=');
          if (parts.Length == 2)
          {
            if (parts[0] == "ID")
            {
              shortID = parts[1];
            }
            options[parts[0]] = parts[1];
            options[parts[0].ToUpper()] = parts[1];
          }
          else if (parts.Length == 1)
          {
            options[parts[0]] = null;
          }
          else
          {
            throw new Exception("Invalid option format: " + option);
          }
        }
      }

      NNEvaluator evaluator = BuildEvaluatorCore(def, referenceEvaluator, options);
      if (def.Options != null)
      {
        evaluator.Options = def.Options;
        evaluator.UpdateActionTemperature();
      }

      if (shortID != null)
      {
        evaluator.ShortID = shortID;
      }

      if (options != null)
      {
        // Currently on a small number of options are supported.  
        if (options.TryGetValue("ValueTemp", out string valueTemp))
        {
          if (options.Count > 1)
          {
            throw new Exception("Implementation limitation: no other options supported in conjunction with Temperature.");
          }
          evaluator = new NNEvaluatorRemapped(evaluator, valueTemp);
        }
        else if (options.TryGetValue("ZeroHistory", out string zeroHistory))
        {
          if (options.Count > 1)
          {
            throw new Exception("Implementation limitation: no other options supported in conjunction with ZeroHistory.");
          }
          else if (zeroHistory != null)
          {
            throw new NotImplementedException("ZeroHistory option not expected to have associated value.");
          }
          evaluator.ZeroHistoryPlanes = true;
        }

      }

      return evaluator;
    }


    public static NNEvaluator BuildEvaluatorCore(NNEvaluatorDef def, NNEvaluator referenceEvaluator, Dictionary<string, string> options)
    {
      // (If this fails, building the evaluator says which file is missing.)
      CeresNetAutoDownload.DownloadMissing(def.Nets.Select(n => n.Net), def.Devices.Select(d => d.Device));

      // A caller which supplies a reference evaluator is asking for a SECOND, independent
      // evaluator which reuses the reference's already loaded network weights
      // (for example the overlapped evaluator of NNEvaluatorSet). 
      if (def.IsShared && referenceEvaluator == null)
      {
        lock (persistentEvaluators)
        {
          if (persistentEvaluators.TryGetValue(def.SharedName, out (NNEvaluatorDef persistedEvaluatorDef, NNEvaluator persistedEvaluator) persisted))
          {
            persisted.persistedEvaluator.NumInstanceReferences++;
            return persisted.persistedEvaluator;
          }
          else
          {
            NNEvaluator evaluator = DoBuildEvaluator(def, referenceEvaluator, options);
            evaluator.PersistentID = def.SharedName;
            evaluator.NumInstanceReferences++;
            persistentEvaluators[def.SharedName] = (def, evaluator);
            return evaluator;
          }
        }
      }
      else
      {
        return DoBuildEvaluator(def, referenceEvaluator, options);
      }
    }

    public static void ReleasePersistentEvaluators(string id)
    {
      lock (persistentEvaluators)
      {
        persistentEvaluators.Clear();
      }
    }


    static readonly object onnxFileWriteLock = new();


    /// <summary>
    /// Resolves the reference evaluator (if any) to the single underlying evaluator for the given
    /// device index, so a TensorRT-native overlap evaluator can share the reference's engine.
    /// Mirrors the per-index unwrapping done for the CUDA path (handles NNEvaluatorSplit).
    /// </summary>
    static NNEvaluator ReferenceForDevice(NNEvaluator referenceEvaluator, int referenceEvaluatorIndex)
    {
      if (referenceEvaluator is NNEvaluatorSplit split)
      {
        return referenceEvaluatorIndex < split.Evaluators.Length ? split.Evaluators[referenceEvaluatorIndex] : null;
      }
      return referenceEvaluator;
    }


    static NNEvaluator Singleton(NNEvaluatorNetDef netDef, NNEvaluatorDeviceDef deviceDef,
                                 NNEvaluator referenceEvaluator, int referenceEvaluatorIndex,
                                 Dictionary<string, string> optionsDict,
                                 NNEvaluatorOptions optionsEvaluator)
    {
      // If a remote host is specified, create a remote evaluator instead of a local one.
      if (deviceDef.RemoteHost != null)
      {
        return BuildRemote(netDef, [deviceDef], optionsDict);
      }

      NNEvaluator ret = null;

      const bool LOW_PRIORITY = false;

      const bool TRT_SHARED = false; // TODO: when is this needed,  when pooled?

      // For ONNX files loaded directly, now way to really know of WDL/MLH present.
      const bool DEFAULT_HAS_WDL = true;
      const bool DEFAULT_HAS_MLH = false;
      const bool DEFAULT_HAS_UNCERTAINTYV = true;
      const bool DEFAULT_HAS_UNCERTAINTYP = true;
      const bool DEFAULT_HAS_ACTION = false;
      const bool DEFAULT_HAS_STATE = false;

      const int DEFAULT_MAX_BATCH_SIZE = 2048;
      const int TRT_MAX_BATCH_SIZE = 1024; // See note in ONNXExecutor, possibly configuring profile to include large batches hinders performance.
      const bool ONNX_SCALE_50_MOVE_COUNTER = false; // BT2 already inserts own node to adjust

      bool isTensorRTNative = deviceDef.OverrideEngineType?.Contains("TensorRTNative", StringComparison.OrdinalIgnoreCase) == true;

      switch (netDef.Type)
      {
        case NNEvaluatorType.ONNXViaTRT:
        case NNEvaluatorType.ONNXViaORT:

          bool viaTRT = netDef.Type == NNEvaluatorType.ONNXViaTRT
             || (deviceDef.OverrideEngineType != null && deviceDef.OverrideEngineType.StartsWith("TensorRT16"));
          int maxONNXBatchSize = viaTRT ? TRT_MAX_BATCH_SIZE : DEFAULT_MAX_BATCH_SIZE;
          maxONNXBatchSize = Math.Min(maxONNXBatchSize, deviceDef.MaxBatchSize ?? DEFAULT_MAX_BATCH_SIZE);
          bool netIDExistsAsIS = File.Exists(netDef.NetworkID) || File.Exists(netDef.NetworkID + ".onnx");
          string pathLc0Networks = CeresUserSettingsManager.Settings.DirLC0Networks;
          string fullFN = (netIDExistsAsIS || string.IsNullOrEmpty(pathLc0Networks)) ? netDef.NetworkID : Path.Combine(CeresUserSettingsManager.Settings.DirLC0Networks, netDef.NetworkID);
          const bool VALUE_IS_LOGISTIC = false;

          NNEvaluatorOptions options = new NNEvaluatorOptions().OptionsWithOptionsDictApplied(optionsDict);

          if (!fullFN.ToUpper().Contains("ONNX"))
          {
            fullFN += ".onnx";
          }

          if (isTensorRTNative)
          {
            return NNEvaluatorTensorRT.BuildEvaluator(netDef, gpuIDs: [deviceDef.DeviceIndex], options,
                                                      ONNXNetExecutor.NetTypeEnum.LC0, fullFN,
                                                      referenceEvaluator: ReferenceForDevice(referenceEvaluator, referenceEvaluatorIndex));
          }
          ret = new NNEvaluatorONNX(netDef.ShortID, fullFN, null, deviceDef.Type, deviceDef.DeviceIndex, useTRT: viaTRT,
                                            ONNXNetExecutor.NetTypeEnum.LC0, maxONNXBatchSize,
                                            netDef.Precision, DEFAULT_HAS_WDL, DEFAULT_HAS_MLH,
                                            DEFAULT_HAS_UNCERTAINTYV, DEFAULT_HAS_UNCERTAINTYP, DEFAULT_HAS_ACTION,
                                            null, null, null, null, VALUE_IS_LOGISTIC, ONNX_SCALE_50_MOVE_COUNTER,
                                            false, useHistory: true, hasState: DEFAULT_HAS_STATE, options: options);
          break;

        case NNEvaluatorType.TRT:
          string fullFNTRT = Path.Combine(CeresUserSettingsManager.Settings.DirLC0Networks, netDef.NetworkID) + ".onnx";
          ret = new NNEvaluatorEngineTensorRT(netDef.NetworkID, fullFNTRT, DEFAULT_HAS_WDL, DEFAULT_HAS_MLH, DEFAULT_HAS_UNCERTAINTYV, deviceDef.DeviceIndex,
                                            NNEvaluatorEngineTensorRTConfig.NetTypeEnum.LC0,
                                            deviceDef.MaxBatchSize ?? DEFAULT_MAX_BATCH_SIZE, netDef.Precision,
                                            NNEvaluatorEngineTensorRTConfig.TRTPriorityLevel.Medium, null, false, TRT_SHARED);
          break;

        case NNEvaluatorType.RandomWide:
          ret = new NNEvaluatorRandom(NNEvaluatorRandom.RandomType.WidePolicy, true);
          break;

        case NNEvaluatorType.RandomNarrow:
          ret = new NNEvaluatorRandom(NNEvaluatorRandom.RandomType.NarrowPolicy, true);
          break;

        case NNEvaluatorType.Synthetic:
          ret = new NNEvaluatorSynthetic(NNEvaluatorSynthetic.Settings.FromOptions(optionsDict));
          break;

        case NNEvaluatorType.Ceres:
          string[] CERES_ENGINE_TYPES = { "CUDA", "CUDA16", "CUDA32",
                                          "TENSORRTNATIVE",
                                          "TENSORRT", "TENSORRT16", "TENSORRT32",
                                          "TORCHSCRIPT", NNEvaluatorCNET.ENGINE_TYPE};
          if (deviceDef.OverrideEngineType != null && !CERES_ENGINE_TYPES.Contains(deviceDef.OverrideEngineType.ToUpper()))
          {
            throw new Exception($"Ceres engine type not specified or invalid: {deviceDef.OverrideEngineType}."
              + System.Environment.NewLine + "Valid types: " + string.Join(", ", CERES_ENGINE_TYPES));
          }

          if (NNEvaluatorCNET.ENGINE_TYPE.Equals(deviceDef.OverrideEngineType, StringComparison.OrdinalIgnoreCase))
          {
            // Kernels of its own instead of TensorRT, from a .cnet file with the name of the net.
            return BuildCNET(netDef.NetworkID, [deviceDef.DeviceIndex], null, optionsDict, optionsEvaluator, deviceDef.Type == NNDeviceType.CPU);
          }

          bool isTorchscipt = deviceDef.OverrideEngineType?.Contains("TORCHSCRIPT", StringComparison.OrdinalIgnoreCase) == true;

          // TODO: Derive these values from NNEvaluatorOptions in the definition object
          const bool ENABLE_PROFILING = false;
          const bool USE_HISTORY = true;
          const bool HAS_UNCERTAINTY_V = true;
          const bool HAS_UNCERTAINTY_P = true;

          bool useTensorRT = false;
          bool useFP16 = true;
          if (deviceDef.Type == NNDeviceType.GPU)
          {
            // Default is CUDA 16 bit execution, but look for override.
            useTensorRT = deviceDef.OverrideEngineType != null && deviceDef.OverrideEngineType.ToUpper().StartsWith("TENSORRT");
            useFP16 = !(deviceDef.OverrideEngineType != null && deviceDef.OverrideEngineType.ToUpper().Contains("32"));
          }

          string onnxFileName = null;

          string shortID = optionsDict != null && optionsDict.TryGetValue("ID", out string id) ? id : netDef.NetworkID;
          string netFileName = onnxFileName ?? netDef.NetworkID;
          string extUpper = Path.GetExtension(netFileName).ToUpper();
          if (extUpper != ".ONNX" && extUpper != ".ENGINE" && extUpper != ".PLAN" && !isTorchscipt)
          {
            netFileName += ".onnx";
          }

          if (!File.Exists(netFileName))
          {
            netFileName = Path.Combine(CeresUserSettingsManager.Settings.DirCeresNetworks, netFileName);
          }
          if (!File.Exists(netFileName))
          {
            throw new Exception($"Ceres net {netFileName} not found. Use valid full path or set source directory using DirCeresNetworks in Ceres.json");
          }

          NNEvaluatorOptionsCeres optionsCeres = (optionsEvaluator as NNEvaluatorOptionsCeres) ?? new NNEvaluatorOptionsCeres();
          optionsCeres = optionsCeres.OptionsWithOptionsDictApplied(optionsDict) as NNEvaluatorOptionsCeres;

          int maxCeresBatchSize = useTensorRT ? TRT_MAX_BATCH_SIZE : DEFAULT_MAX_BATCH_SIZE;
          maxCeresBatchSize = deviceDef.MaxBatchSize.HasValue ? Math.Min(deviceDef.MaxBatchSize.Value, maxCeresBatchSize) : maxCeresBatchSize;

          if (isTorchscipt)
          {
            if (BuildTorchscriptEvaluator == null)
            {
              throw new Exception("NNEvaluatorFactory.BuildTorchscriptEvaluator static variable must be initialized.");
            }

            const bool USE_BFLOAT = false;
            NNEvaluator evaluatorTS = BuildTorchscriptEvaluator(netFileName, deviceDef.DeviceIndex, optionsCeres, USE_BFLOAT);
            if (evaluatorTS == null)
            {
              throw new Exception("BuildTorchscriptEvaluator returned null.");
            }

            return evaluatorTS;
          }
          else if (isTensorRTNative)
          {
            if (optionsCeres.HeadOverrides != null)
            {
              throw new NotImplementedException("Ceres TensorRT Native evaluator does not yet support head overrides.");
            }

            return NNEvaluatorTensorRT.BuildEvaluator(netDef, gpuIDs: [deviceDef.DeviceIndex], optionsCeres,
                                                      referenceEvaluator: ReferenceForDevice(referenceEvaluator, referenceEvaluatorIndex));
          }
          else
          {
            NNEvaluatorONNX onnxEngine = new(shortID, netFileName, null,
                                             deviceDef.Type, deviceDef.DeviceIndex, useTensorRT,
                                             ONNXNetExecutor.NetTypeEnum.TPG,
                                             maxCeresBatchSize,
                                             useFP16 ? NNEvaluatorPrecision.FP16 : NNEvaluatorPrecision.FP32,
                                             true, true, HAS_UNCERTAINTY_V, HAS_UNCERTAINTY_P, optionsCeres.UseAction,
                                             "policy", "value", "mlh", "unc", true,
                                             ENABLE_PROFILING, false, USE_HISTORY, optionsCeres,
                                             true, optionsCeres.UsePriorState, optionsCeres.HeadOverrides);

            onnxEngine.ConverterToFlatFromTPG = (options, o, f1) => TPGConvertersToFlat.ConvertToFlatTPGFromTPG(options, o, f1.Span);
            onnxEngine.ConverterToFlat = (options, o, history, squaresBytes, squares, legalMoveIndices)
              => TPGConvertersToFlat.ConvertToFlatTPG(options, o, history, squaresBytes, squares, legalMoveIndices);

            onnxEngine.UpdateActionTemperature();

            return onnxEngine;
          }

        case NNEvaluatorType.LC0:
          INNWeightsFileInfo net = NNWeightsFiles.LookupNetworkFile(netDef.NetworkID);
          if ((net as NNWeightsFileLC0).Format == NNWeightsFileLC0.FormatType.EmbeddedONNX)
          {
            NNWeightsFileLC0 netDefONNX = net as NNWeightsFileLC0;

            LC0ProtobufNet pbn = LC0ProtobufNet.LoadedNet(net.FileName);
            Debug.Assert(pbn.Net.Format.NetworkFormat.Network == Pblczero.NetworkFormat.NetworkStructure.NetworkOnnx);

            // Extract the ONNX to another file.
            string tempFN = net.FileName.Replace(".pb", "").Replace(".PB", "") + ".onnx";
            if (!File.Exists(tempFN))
            {
              lock (onnxFileWriteLock)
              {
                Console.WriteLine($"The ONNX protobuf from the LC0 PB file is extracted to {tempFN}");
                File.WriteAllBytes(tempFN, pbn.Net.OnnxModel.Model);
              }
            }

            bool useTRT = tempFN.ToUpper().Contains(".TRT"); // TODO: TEMPORARY HACK - way to request using TRT
            if (useTRT)
            {
              return new NNEvaluatorEngineTensorRT(netDef.NetworkID, tempFN, net.IsWDL, net.HasMovesLeft,
                                                   net.HasUncertaintyV, deviceDef.DeviceIndex,
                                                   NNEvaluatorEngineTensorRTConfig.NetTypeEnum.LC0,
                                                   1024, netDef.Precision, //netDef.Precision,
                                                   NNEvaluatorEngineTensorRTConfig.TRTPriorityLevel.Medium, null, false, TRT_SHARED);
            }
            else
            {
              // TODO: consider if we could/should delete the temporary file when
              //       it has been consumed by the ONNX engine constructor.
              // TODO: consider possibility of other precisions than FP32
              const bool USE_TRT = false;

              NNEvaluatorOptions optionsEvaluatorONNX = new NNEvaluatorOptions().OptionsWithOptionsDictApplied(optionsDict);

              //               NNEvaluatorPrecision precision = netDef.NetworkID.Contains(".16") ? NNEvaluatorPrecision.FP16 : NNEvaluatorPrecision.FP32;
              return new NNEvaluatorONNX(netDef.NetworkID, tempFN, null, deviceDef.Type, deviceDef.DeviceIndex, USE_TRT,
                                         ONNXNetExecutor.NetTypeEnum.LC0, 1024,
                                         netDef.Precision, netDefONNX.IsWDL, netDefONNX.HasMovesLeft,
                                         netDefONNX.HasUncertaintyV, netDefONNX.HasUncertaintyP, false,
                                         pbn.Net.OnnxModel.OutputValue, pbn.Net.OnnxModel.OutputWdl,
                                         pbn.Net.OnnxModel.OutputPolicy, pbn.Net.OnnxModel.OutputMlh, false, ONNX_SCALE_50_MOVE_COUNTER,
                                         false, options: optionsEvaluatorONNX);
            }
          }
          else
          {
            NNEvaluatorCUDA referenceEvaluatorCast = null;

            if (referenceEvaluator != null)
            {
              if (referenceEvaluator is NNEvaluatorCUDA)
              {
                referenceEvaluatorCast = referenceEvaluator as NNEvaluatorCUDA;
              }
              else if (referenceEvaluator is NNEvaluatorSplit)
              {
                referenceEvaluatorCast = ((NNEvaluatorSplit)referenceEvaluator).Evaluators[referenceEvaluatorIndex] as NNEvaluatorCUDA;
              }
            }

            // Determine max batch size.
            int maxSearchBatchSize = CeresUserSettingsManager.Settings.MaxBatchSize;
            int maxBatchSize = maxSearchBatchSize;
            if (deviceDef.MaxBatchSize.HasValue)
            {
              maxBatchSize = Math.Min(deviceDef.MaxBatchSize.Value, maxSearchBatchSize);
            }

            bool enableCUDAGraphs = CeresUserSettingsManager.Settings.EnableCUDAGraphs;

            // TODO: should the NNEvaluatorCUDA constructor accept options directly so it can see them immediately?
            NNEvaluatorCUDA evaluator = new(net as NNWeightsFileLC0, deviceDef.DeviceIndex, maxBatchSize,
                                             false, netDef.Precision, false, enableCUDAGraphs, 1, referenceEvaluatorCast);
            evaluator.Options = new NNEvaluatorOptions().OptionsWithOptionsDictApplied(optionsDict);

            // Possibly specialize as NNEvaluatorSubBatchedWithTarget if device batch size is set.
            bool useTargetedEvaluator = (deviceDef.PredefinedOptimalBatchPartitions != null
                                      || (deviceDef.MaxBatchSize.HasValue && deviceDef.MaxBatchSize.Value < maxSearchBatchSize));
            if (useTargetedEvaluator)
            {
              return new NNEvaluatorSubBatchedWithTarget(evaluator,
                                                         deviceDef.MaxBatchSize.Value,
                                                         deviceDef.OptimalBatchSize.Value,
                                                         deviceDef.PredefinedOptimalBatchPartitions);
#if NOT
          NNEvaluator copySinglegon = Singleton(def.Nets[0].Net, def.Devices[0].Device, referenceEvaluator);
          NNEvaluatorCompare compare = new NNEvaluatorCompare(subbatched, copySinglegon);
          compare.RunParallel = false;
          return compare;
#endif
            }
            else
            {
              return evaluator;
            }

          }

          break;

        case NNEvaluatorType.LC0EX:
          {
            // Weights: the lc0ex builder's carrier .pb.gz. As for LC0 networks, the name may be given without
            // its extension and is looked for as is (absolute or relative) and then in the LC0 networks directory.
            string dirLC0EX = CeresUserSettingsManager.Settings.DirLC0Networks ?? ".";
            string carrierFN = new[] { "", ".pb.gz", ".pb" }
                                 .SelectMany(ext => new[] { netDef.NetworkID + ext, Path.Combine(dirLC0EX, netDef.NetworkID + ext) })
                                 .FirstOrDefault(File.Exists)
                               ?? throw new Exception($"LC0EX carrier (weights) file not found: {netDef.NetworkID} (also looked in {dirLC0EX})");

            // Executable: option LC0EX=<file>, else <carrier stem>_sm<major><minor>.lc0ex next to the carrier.
            string artifactFN = null;
            if (optionsDict != null && optionsDict.TryGetValue("LC0EX", out string artifactOption) && artifactOption != null)
            {
              artifactFN = Path.IsPathRooted(artifactOption) ? artifactOption
                                                            : Path.Combine(Path.GetDirectoryName(Path.GetFullPath(carrierFN)), artifactOption);
            }
            else
            {
              Base.CUDA.CUDADevice device = Base.CUDA.CUDADevice.GetContext(deviceDef.DeviceIndex);
              string stem = Path.GetFileName(carrierFN);
              foreach (string ext in new[] { ".pb.gz", ".pb", ".gz" })
              {
                if (stem.EndsWith(ext, StringComparison.OrdinalIgnoreCase))
                {
                  stem = stem[..^ext.Length];
                  break;
                }
              }
              artifactFN = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(carrierFN)),
                                        $"{stem}_sm{device.CUDACapabilityMajor}{device.CUDACapabilityMinor}.lc0ex");
            }
            if (!File.Exists(artifactFN))
            {
              throw new Exception($"LC0EX executable not found: {artifactFN} (specify with option LC0EX=<file.lc0ex>).");
            }

            // The evaluator accepts any batch up to the configured maximum (it covers a batch with
            // several program launches as needed). A per-device batch size in the device specification
            // (e.g. "GPU:0[256]") is a sub-batching hint for other backends and is not used here; in particular
            // it must not lower MaxBatchSize, which search does not consult when sizing batches.
            int maxBatchSizeLC0EX = CeresUserSettingsManager.Settings.MaxBatchSize;

            NNEvaluatorOptions optionsLC0EX = new NNEvaluatorOptions().OptionsWithOptionsDictApplied(optionsDict);
            bool useGraphsLC0EX = CeresUserSettingsManager.Settings.EnableCUDAGraphs && optionsLC0EX.EnableCUDAGraphs;

            // Weights are shared automatically between instances on the same GPU (LC0EXExecutable cache),
            // so no reference evaluator plumbing is needed.
            NNEvaluatorLC0EX evaluatorLC0EX = new(carrierFN, artifactFN, deviceDef.DeviceIndex, maxBatchSizeLC0EX, useGraphsLC0EX);
            evaluatorLC0EX.Options = optionsLC0EX;
            return evaluatorLC0EX;
          }

        case NNEvaluatorType.Fry:
          {
            // The ONNX file, as given (with or without .onnx) or in the Ceres / LC0 networks directories.
            string[] dirsFry = [CeresUserSettingsManager.Settings.DirCeresNetworks, CeresUserSettingsManager.Settings.DirLC0Networks];
            string fryFN = new[] { "", ".onnx" }
                             .SelectMany(ext => new[] { netDef.NetworkID + ext }
                                                .Concat(dirsFry.Where(d => !string.IsNullOrEmpty(d))
                                                               .Select(d => Path.Combine(d, netDef.NetworkID + ext))))
                             .FirstOrDefault(File.Exists)
                           ?? throw new Exception($"Fry ONNX file not found: {netDef.NetworkID} (also looked in {string.Join(", ", dirsFry)})");

            NNEvaluatorOptions optionsFry = new NNEvaluatorOptions().OptionsWithOptionsDictApplied(optionsDict);
            bool useTRTFry = !(optionsDict != null && optionsDict.TryGetValue("TRT", out string trtStr)
                               && (trtStr == "0" || trtStr.Equals("false", StringComparison.OrdinalIgnoreCase)));
            float? sharpnessFry = optionsDict != null && optionsDict.TryGetValue("VSHARP", out string sharpStr)
                                ? float.Parse(sharpStr, System.Globalization.CultureInfo.InvariantCulture)
                                : null;
            int runBatchFry = optionsDict != null && optionsDict.TryGetValue("RUNBATCH", out string runBatchStr)
                            ? int.Parse(runBatchStr)
                            : NNEvaluatorFry.DEFAULT_RUN_BATCH_SIZE;

            NNEvaluatorFry evaluatorFry = new(fryFN, deviceDef.DeviceIndex, CeresUserSettingsManager.Settings.MaxBatchSize,
                                              useTRTFry, useFP16: netDef.Precision != NNEvaluatorPrecision.FP32,
                                              sharpnessFry, optionsFry.OptimizationLevel, runBatchFry);
            evaluatorFry.Options = optionsFry;
            return evaluatorFry;
          }

        case NNEvaluatorType.ComboPhased:
          // TODO:
          if (ComboPhasedFactory == null)
          {
            throw new Exception("NNEvaluatorFactory.ComboPhasedFactory static variable must be initialized.");
          }

          if (Custom1Options == null && optionsDict != null && optionsDict != null)
          {
            throw new NotImplementedException("Cannot apply options to ComboPhased without Custom1Options.");
          }
          NNEvaluatorOptions optionsPhased = CustomPhasedOptions ?? new NNEvaluatorOptions();
          ret = ComboPhasedFactory(netDef.NetworkID, deviceDef.DeviceIndex, referenceEvaluator, optionsPhased, optionsDict);
          break;

        case NNEvaluatorType.Custom1:
          if (Custom1Factory == null)
          {
            throw new Exception("NNEvaluatorFactory.Custom1Factory static variable must be initialized.");
          }
          if (Custom1Options == null && optionsDict != null && optionsDict != null)
          {
            throw new NotImplementedException("Cannot apply options to Custom1 without Custom1Options.");
          }
          NNEvaluatorOptions options1 = Custom1Options ?? new NNEvaluatorOptions();
          ret = Custom1Factory(netDef.NetworkID, deviceDef.DeviceIndex, referenceEvaluator, options1, optionsDict);
          break;

        case NNEvaluatorType.Custom2:
          if (Custom2Factory == null)
          {
            throw new Exception("NNEvaluatorFactory.Custom2Factory static variable must be initialized.");
          }
          if (Custom1Options == null && optionsDict != null && optionsDict != null)
          {
            throw new NotImplementedException("Cannot apply options to Custom2 without Custom1Options.");
          }
          NNEvaluatorOptions options2 = Custom2Options ?? new NNEvaluatorOptions();
          ret = Custom2Factory(netDef.NetworkID, deviceDef.DeviceIndex, referenceEvaluator, options2, optionsDict);
          break;

        default:
          throw new Exception($"Requested neural network evaluator type not supported: {netDef.Type}");
      }

      if (optionsEvaluator != null)
      {
        ret.Options = optionsEvaluator;
      }

      return ret;
    }


    static NNEvaluator BuildCNET(string netID, int[] deviceIndices, double[] fractions, Dictionary<string, string> optionsDict, NNEvaluatorOptions options, bool onProcessor = false)
    {
      NNEvaluatorOptionsCeres optionsCNET = (options as NNEvaluatorOptionsCeres) ?? new NNEvaluatorOptionsCeres();
      optionsCNET = optionsCNET.OptionsWithOptionsDictApplied(optionsDict) as NNEvaluatorOptionsCeres;
      if (optionsCNET.HeadOverrides != null)
      {
        throw new NotImplementedException("The CNET evaluator does not support head overrides.");
      }
      return onProcessor ? NNEvaluatorCNET.BuildEvaluatorForProcessor(netID, numThreads: deviceIndices[0], optionsCNET)
                         : NNEvaluatorCNET.BuildEvaluator(netID, deviceIndices, optionsCNET, fractions);
    }


    static NNEvaluator BuildDeviceCombo(NNEvaluatorDef def, NNEvaluator referenceEvaluator,
                                        Dictionary<string, string> options)
    {
      Debug.Assert(def.Nets.Length == 1);

      // Build underlying device evaluators in parallel
      NNEvaluator[] evaluators = new NNEvaluator[def.Devices.Length];
      float[] fractions = new float[def.Devices.Length];

      try
      {
        // Option to disable if problems are seen
        const bool PARALLEL_INIT_ENABLED = true;

        Parallel.For(0, def.Devices.Length, new ParallelOptions() { MaxDegreeOfParallelism = PARALLEL_INIT_ENABLED ? int.MaxValue : 1 },
          delegate (int i)
          {
            if (def.Nets.Length == 1)
            {
              evaluators[i] = Singleton(def.Nets[0].Net, def.Devices[i].Device, referenceEvaluator, i, options, def.Options);
            }
            else
            {
              evaluators[i] = BuildNetCombo(def, referenceEvaluator, options);
            }

            fractions[i] = def.Devices[i].Fraction;
          });
      }
      catch (Exception exc)
      {
        throw new Exception($"Exception in initialization of NNEvaluator: {def}" + exc);
      }

      // Combine together devices
      return def.DeviceCombo switch
      {
        NNEvaluatorDeviceComboType.Split => new NNEvaluatorSplit(evaluators, fractions, def.MinSplitNumPositions),
        NNEvaluatorDeviceComboType.RoundRobin => new NNEvaluatorRoundRobin(evaluators),
        NNEvaluatorDeviceComboType.Pooled => new NNEvaluatorPooled(evaluators, NNEvaluatorPooled.DefaultBatchSizeThreshold, NNEvaluatorPooled.DefaultBatchDelayMS,
                                                                       deviceIndices: def.Devices.Select(d => d.Device.DeviceIndex).ToArray()),
        NNEvaluatorDeviceComboType.Compare => new NNEvaluatorCompare(evaluators),
        _ => throw new NotImplementedException()
      };
    }


    static NNEvaluator BuildNetCombo(NNEvaluatorDef def, NNEvaluator referenceEvaluator, Dictionary<string, string> options)
    {
      Debug.Assert(def.Devices.Length == 1);

      // Build underlying device evaluators in parallel
      NNEvaluator[] evaluators = new NNEvaluator[def.Nets.Length];
      float[] weightsValue = new float[def.Nets.Length];
      float[] weightsValue2 = new float[def.Nets.Length];
      float[] weightsPolicy = new float[def.Nets.Length];
      float[] weightsM = new float[def.Nets.Length];
      float[] weightsU = new float[def.Nets.Length];
      float[] weightsUPolicy = new float[def.Nets.Length];
      Parallel.For(0, def.Nets.Length, delegate (int i)
      {
        evaluators[i] = Singleton(def.Nets[i].Net, def.Devices[0].Device, referenceEvaluator, i, options, def.Options);
        weightsValue[i] = def.Nets[i].WeightValue;
        weightsValue2[i] = def.Nets[i].WeightValue2;
        weightsPolicy[i] = def.Nets[i].WeightPolicy;
        weightsM[i] = def.Nets[i].WeightM;
        weightsU[i] = def.Nets[i].WeightU;
        weightsUPolicy[i] = def.Nets[i].WeightUPolicy;
      });



      return def.NetCombo switch
      {
        NNEvaluatorNetComboType.WtdAverage => new NNEvaluatorLinearCombo(evaluators, weightsValue, weightsValue2,
                                                                         weightsPolicy, weightsM, weightsU, weightsUPolicy, null),
        NNEvaluatorNetComboType.Compare => new NNEvaluatorCompare(evaluators),

        NNEvaluatorNetComboType.DynamicByPos => new NNEvaluatorDynamicByPos(evaluators, def.DynamicByPosPredicate),

        _ => throw new NotImplementedException()
      };
    }



    #region Remote helpers and balanced device groups

    /// <summary>
    /// Builds a single NNEvaluatorRemote serving all the given devices (which must share one remote host).
    /// The server builds its own (possibly multi-GPU) evaluator for "GPU:i,j#engine" and balances across its GPUs.
    /// </summary>
    static NNEvaluatorRemote BuildRemote(NNEvaluatorNetDef netDef, NNEvaluatorDeviceDef[] deviceDefs,
                                         Dictionary<string, string> optionsDict)
    {
      NNEvaluatorDeviceDef first = deviceDefs[0];
      if (deviceDefs.Any(d => d.RemoteHost != first.RemoteHost || d.RemotePort != first.RemotePort
                           || d.StreamIndex != first.StreamIndex))
      {
        throw new Exception("All devices of a remote evaluator must use the same host/port (and stream).");
      }

      // Reconstruct the network specification string from the netDef.
      string netPrefix = netDef.Type switch
      {
        NNEvaluatorType.LC0 => "LC0",
        NNEvaluatorType.LC0EX => "LC0EX",
        NNEvaluatorType.Ceres => "Ceres",
        NNEvaluatorType.ONNXViaTRT => "ONNX_TRT",
        NNEvaluatorType.ONNXViaORT => "ONNX_ORT",
        NNEvaluatorType.TRT => "TRT",
        _ => netDef.Type.ToString()
      };
      string netSpecStr;
      string originalSpec = netDef.ShortID;
      if (originalSpec != null && originalSpec.StartsWith("~"))
      {
        // Registered net alias (e.g. "~T3_DISTILL2_512_15_FP16_TRT"): send the alias itself so the server resolves it
        // with its own RegisteredNets and network directories. Client-side resolution yields a bare file name
        // (or a client-local path) plus precision, which the server cannot locate.
        netSpecStr = originalSpec.Split('|')[0];
      }
      else
      {
        netSpecStr = netPrefix + ":" + netDef.NetworkID;

        // Preserve non-default precision (FP16 is the parser default).
        netSpecStr += netDef.Precision switch
        {
          NNEvaluatorPrecision.FP32 => "#32",
          NNEvaluatorPrecision.Int8 => "#8",
          _ => ""
        };
      }

      // Reconstruct the device specification string (without @hostname), preserving the engine override
      // (otherwise the server silently falls back to its default engine, e.g. ONNX Runtime).
      string devSpecStr = "GPU:" + string.Join(",", deviceDefs.Select(d => d.DeviceIndex));
      if (!string.IsNullOrEmpty(first.OverrideEngineType))
      {
        devSpecStr += "#" + first.OverrideEngineType;
      }

      string optionsStr = optionsDict != null && optionsDict.Count > 0
        ? string.Join(";", optionsDict.Select(kv => kv.Value != null ? $"{kv.Key}={kv.Value}" : kv.Key))
        : null;

      int maxBatchSize = first.MaxBatchSize ?? (1024 * deviceDefs.Length);
      return new NNEvaluatorRemote(first.RemoteHost, first.RemotePort,
                                   netSpecStr, devSpecStr, optionsStr,
                                   useCompression: true,
                                   maxBatchSize: maxBatchSize,
                                   streamIndex: first.StreamIndex);
    }


    /// <summary>
    /// Builds one sub-evaluator per device group (see NNDevicesSpecificationString "+" syntax)
    /// and combines them in a calibrated balanced NNEvaluatorSplit.
    ///   - remote group: one NNEvaluatorRemote for all its devices (one TCP connection per host)
    ///   - local group with one device: Singleton
    ///   - local group with several devices: built as its own (non-grouped) definition,
    ///     so e.g. multi-GPU TensorRTNative uses the native multi-GPU evaluator
    /// </summary>
    static NNEvaluator BuildGroupedBalanced(NNEvaluatorDef def, NNEvaluator referenceEvaluator, Dictionary<string, string> options)
    {
      if (def.Nets.Length != 1)
      {
        throw new Exception("Device groups ('+' device syntax) currently support only a single network.");
      }
      if (def.Devices.Any(d => d.Device.GroupIndex < 0))
      {
        throw new Exception("Either all or none of the devices must belong to a device group.");
      }

      NNEvaluatorNetDef netDef = def.Nets[0].Net;
      IGrouping<int, (NNEvaluatorDeviceDef Device, float Fraction)>[] groups
        = def.Devices.GroupBy(d => d.Device.GroupIndex).OrderBy(g => g.Key).ToArray();

      NNEvaluator[] evaluators = new NNEvaluator[groups.Length];
      string[] names = new string[groups.Length];

      Parallel.For(0, groups.Length, i =>
      {
        NNEvaluatorDeviceDef[] devs = groups[i].Select(d => d.Device).ToArray();
        string engine = devs[0].OverrideEngineType != null ? "#" + devs[0].OverrideEngineType : "";
        string indices = string.Join(",", devs.Select(d => d.DeviceIndex));

        if (devs[0].RemoteHost != null)
        {
          names[i] = $"GPU:{indices}{engine}@{devs[0].RemoteHost}";
          evaluators[i] = BuildRemote(netDef, devs, options);
        }
        else if (devs.Length == 1)
        {
          names[i] = $"GPU:{indices}{engine}";
          evaluators[i] = Singleton(netDef, devs[0], referenceEvaluator, i, options, def.Options);
        }
        else
        {
          names[i] = $"GPU:{indices}{engine}";
          (NNEvaluatorDeviceDef, float)[] subDevices = groups[i].Select(d => (d.Device with { GroupIndex = -1 }, d.Fraction)).ToArray();
          NNEvaluatorDef subDef = new NNEvaluatorDef(def.NetCombo, def.Nets, NNEvaluatorDeviceComboType.Split,
                                                     subDevices, def.OptionsString, null);
          subDef.Options = def.Options;
          evaluators[i] = DoBuildEvaluator(subDef, referenceEvaluator, options);
        }
      });

      return NNEvaluatorSplit.CreateBalanced(evaluators, names, calibrationCacheKey: def.ToString());
    }

    #endregion

    static NNEvaluator DoBuildEvaluator(NNEvaluatorDef def, NNEvaluator referenceEvaluator, Dictionary<string, string> options)
    {
      // "+"-joined device groups -> calibrated balanced split across groups.
      if (def.Devices.Any(d => d.Device.GroupIndex >= 0))
      {
        return BuildGroupedBalanced(def, referenceEvaluator, options);
      }

      if (def.DeviceCombo == NNEvaluatorDeviceComboType.Single && def.DeviceIndices.Length > 1)
      {
        throw new Exception("DeviceComboType.Single is not expected when number of DeviceIndices is greater than 1.");
      }

      // Several devices which all live on one remote host (e.g. "GPU:0,1,2#TensorRTNative@HOP") are served
      // by a single remote evaluator over one connection. The server then runs its own multi-device evaluator
      // (for TensorRTNative the native multi-GPU engine pool), just as that device string would locally,
      // rather than the client splitting every batch evenly over one single-device remote evaluator per GPU.
      if (def.NetCombo == NNEvaluatorNetComboType.Single
       && def.DeviceCombo == NNEvaluatorDeviceComboType.Split
       && def.Devices.Length > 1
       && def.Devices.All(d => d.Device.RemoteHost != null
                            && d.Device.RemoteHost == def.Devices[0].Device.RemoteHost
                            && d.Device.RemotePort == def.Devices[0].Device.RemotePort
                            && d.Device.StreamIndex == def.Devices[0].Device.StreamIndex
                            && d.Device.OverrideEngineType == def.Devices[0].Device.OverrideEngineType
                            && d.Fraction == def.Devices[0].Fraction))
      {
        return BuildRemote(def.Nets[0].Net, def.Devices.Select(d => d.Device).ToArray(), options);
      }

      // TODO: restore implementation, test more to see if faster or memory efficient
      const bool LC0_SERVER_ENABLE_MULTI_GPU = false; // seems somewhat slower
      if (LC0_SERVER_ENABLE_MULTI_GPU
            && def.NetCombo == NNEvaluatorNetComboType.Single
            && def.Devices.Length > 1
            && def.Devices[0].Device.Type == NNDeviceType.GPU
            && def.Nets[0].Net.Type == NNEvaluatorType.LC0)
      {
        int[] deviceIndices = new int[def.Devices.Length];
        for (int i = 0; i < def.Devices.Length; i++)
        {
          throw new NotImplementedException();
        }
      }

      if (def.DeviceCombo != NNEvaluatorDeviceComboType.Single)
      {
        // Check for special case: Split with TensorRTNative on all devices with identical nets
        // In this case, use FromDefinition which handles multi-GPU natively
        if (def.DeviceCombo == NNEvaluatorDeviceComboType.Split
            && def.Devices.Length > 0
            && def.Nets.Length > 0)
        {
          bool allTensorRTNative = def.Devices.All(d => d.Device.OverrideEngineType?.Contains("TensorRTNative", StringComparison.OrdinalIgnoreCase) == true);

          bool allNetsMatch = (def.Nets.Length == 1 || def.Nets.All(n => n.Net.Equals(def.Nets[0].Net)))
                           && def.Nets[0].Net.Type != NNEvaluatorType.Fry; // Fry nets have their own evaluator

          // Never take the native multi-GPU path for remote devices (it would silently build locally).
          bool anyRemote = def.Devices.Any(d => d.Device.RemoteHost != null);

          if (allTensorRTNative && allNetsMatch && !anyRemote)
          {
            def.Options = new NNEvaluatorOptionsCeres().OptionsWithOptionsDictApplied(options);
            return NNEvaluatorTensorRT.FromDefinition(def, def.Options, def.DeviceIndices);
          }

          // The same for the engine without TensorRT.
          bool allCNET = def.Devices.All(d => d.Device.Type == NNDeviceType.GPU
                                           && NNEvaluatorCNET.ENGINE_TYPE.Equals(d.Device.OverrideEngineType, StringComparison.OrdinalIgnoreCase));
          if (allCNET && allNetsMatch && !anyRemote && def.Nets[0].Net.Type == NNEvaluatorType.Ceres)
          {
            bool equalFractions = def.Devices.All(d => d.Fraction == def.Devices[0].Fraction);
            return BuildCNET(def.Nets[0].Net.NetworkID, def.DeviceIndices, equalFractions ? null : def.Devices.Select(d => (double)d.Fraction).ToArray(), options, def.Options);
          }
        }

        return BuildDeviceCombo(def, referenceEvaluator, options);
      }
      else if (def.NetCombo != NNEvaluatorNetComboType.Single)
      {
        return BuildNetCombo(def, referenceEvaluator, options);
      }
      else
      {
        return Singleton(def.Nets[0].Net, def.Devices[0].Device, referenceEvaluator, 0, options, def.Options);
      }
    }


  }
}
