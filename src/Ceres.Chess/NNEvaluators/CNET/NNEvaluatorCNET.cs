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
using System.IO;
using System.Linq;

using Ceres.Base.Misc;
using Ceres.Chess.NNBackends.CNET;
using Ceres.Chess.NNBackends.ONNXRuntime;
using Ceres.Chess.NNEvaluators.Ceres.TPG;
using Ceres.Chess.NNEvaluators.TensorRT;
using Ceres.Chess.UserSettings;

#endregion

namespace Ceres.Chess.NNEvaluators.CNET
{
  /// <summary>
  /// Evaluator for int8 Ceres nets which run with CUDA kernels of their own (see CNETEngine), without TensorRT.
  /// Loads in about a second and takes any batch size. Device specification for example "GPU:0#CNET".
  ///
  /// The net is a .cnet file made from the ONNX file of an int8 net. It is looked for under the name of the net with this
  /// extension, so that the same net specification works for both engines. The file says how the net is run, so other
  /// nets and faster kernels need a new file, but no change here.
  ///
  /// With several GPUs ("GPU:0,1#CNET") one evaluator divides each batch among them.
  ///
  /// Without a graphics card: "CPU:0#CNET" calculates on the processor with all its threads, "CPU:16#CNET"
  /// with 16 of them. The file needs the weights for processors; it may have only these.
  ///
  /// So that nobody needs the weights for the other kind of device, there are usually two files of a net: "NET-GPU.cnet" for
  /// graphics cards and "NET-CPU.cnet" for processors. With the net "NET" the one for the device is used.
  ///
  /// Everything around the net (conversion of positions, temperatures, combination of heads, policies) is done
  /// by the base class exactly as for TensorRT.
  /// </summary>
  public sealed class NNEvaluatorCNET : NNEvaluatorTensorRT
  {
    /// <summary>
    /// Name of the engine type in device specifications.
    /// </summary>
    public const string ENGINE_TYPE = "CNET";

    /// <summary>
    /// Largest batch which is accepted (the same as for TensorRT). The engine computes it in several parts.
    /// </summary>
    const int MAX_BATCH_SIZE = 4096;

    /// <summary>
    /// Ends of the names (without extension) of files which are only for graphics cards or only for processors.
    /// </summary>
    const string GPU_SUFFIX = CeresNetDownloader.GPU_SUFFIX, CPU_SUFFIX = CeresNetDownloader.CPU_SUFFIX;

    readonly string description;
    readonly bool onProcessor;

    /// <summary>
    /// Largest number of positions the engine computes in one run, or 0 with several GPUs: these divide a
    /// batch according to their measured speeds, therefore no size of a batch gives each of them full
    /// runs. On a processor it is the number of threads, each of which calculates one position.
    /// </summary>
    readonly int runSize;

    /// <summary>
    /// The engine computes a batch in runs of up to two positions per SM. A partly filled run takes
    /// almost as long as a full one, therefore one full run is preferred (nothing for much less than one run).
    ///
    /// Several runs would not be more efficient, but more visits would be selected without knowing
    /// the results of each other. The search can prepare the next batch during a single run
    /// (measured on a GB300: 2% to 4% fewer positions per second than with two runs of a net 256x10).
    ///
    /// On a processor a run has only one position for each thread, there the nearest number of runs is preferred.
    /// </summary>
    public override int EfficientBatchSize(int numPositions, int maxPositions)
    {
      const float MIN_FRACTION_FIRST_RUN = 0.4f;
      if (runSize == 0 || numPositions < MIN_FRACTION_FIRST_RUN * runSize)
      {
        return 0;
      }

      int numRuns = onProcessor ? Math.Max(1, (int)MathF.Round((float)numPositions / runSize)) : 1;
      return Math.Max(0, Math.Min(numRuns, maxPositions / runSize)) * runSize;
    }


    NNEvaluatorCNET(string fileName, INNEnginePool pool, int[] gpuIDs)
      : base(fileName, ONNXNetExecutor.NetTypeEnum.TPG, EnginePoolMode.Exact, WarmupBatchSizes(pool), null,
             gpuIDs: gpuIDs, softMaxBatchSize: MAX_BATCH_SIZE, enginePool: pool)
    {
      description = pool.ToString();
      onProcessor = pool is CNETProcessorPool;
      runSize = pool switch
      {
        CNETEnginePool => pool.MaxEngineBatchSize,
        CNETProcessorPool processor => processor.NumThreads,
        _ => 0
      };
    }


    /// <summary>
    /// Batch sizes with which the evaluator measures how fast it is. (The engine is not limited to them.)
    /// </summary>
    static int[] WarmupBatchSizes(INNEnginePool pool) => new[] { 8, pool is CNETProcessorPool processor ? processor.NumThreads : pool.MaxEngineBatchSize }.Distinct().Order().ToArray();


    /// <summary>
    /// Builds an evaluator.
    /// </summary>
    /// <param name="netID">name of the net or its ONNX or .cnet file, with or without directory</param>
    /// <param name="gpuIDs">CUDA device indices</param>
    /// <param name="options"></param>
    /// <param name="fractions">if not null, the share of each GPU; otherwise shares are according to measured speed</param>
    public static NNEvaluatorCNET BuildEvaluator(string netID, int[] gpuIDs, NNEvaluatorOptions options, double[] fractions = null)
    {
      string fileName = OpenFile(netID, forProcessor: false, out CNETFile file);
      bool useGraphs = CeresUserSettingsManager.Settings.EnableCUDAGraphs && options.EnableCUDAGraphs;
      CNETEnginePool[] pools = new CNETEnginePool[gpuIDs.Length];
      INNEnginePool pool = null;
      NNEvaluatorCNET evaluator;
      try
      {
        // One after the other, because the engines measure their speed.
        double[] speeds = new double[gpuIDs.Length];
        for (int i = 0; i < gpuIDs.Length; i++)
        {
          pools[i] = new CNETEnginePool(file, gpuIDs[i], useGraphs);
          if (i == 0)
          {
            ConsoleUtils.WriteLineColored(ConsoleColor.Green, $"[CNET]: loaded {Path.GetFileName(fileName)}: {pools[i].Description(file)}");
          }
          ConsoleUtils.WriteLineColored(ConsoleColor.Green, $"[CNET]: GPU {gpuIDs[i]} {pools[i].MeasureSpeed(out speeds[i])}");
        }

        pool = pools.Length == 1 ? pools[0] : new CNETMultiEnginePool(pools, fractions ?? speeds);
        evaluator = new NNEvaluatorCNET(fileName, pool, gpuIDs);
      }
      catch
      {
        if (pool is CNETMultiEnginePool)
        {
          pool.Dispose();
        }
        else
        {
          foreach (CNETEnginePool p in pools)
          {
            p?.Dispose();
          }
        }
        throw;
      }

      return Complete(evaluator, options);
    }


    /// <summary>
    /// Builds an evaluator which calculates on the processor (CPU).
    /// </summary>
    /// <param name="netID">name of the net or its ONNX or .cnet file, with or without directory</param>
    /// <param name="numThreads">number of threads (at most those of the processor), or 0 for all</param>
    /// <param name="options"></param>
    public static NNEvaluatorCNET BuildEvaluatorForProcessor(string netID, int numThreads, NNEvaluatorOptions options)
    {
      string fileName = OpenFile(netID, forProcessor: true, out CNETFile file);
      if (file.ProcessorConstantsBytes == 0)
      {
        throw new Exception($"{fileName} has only weights for graphics cards. To run this net on the processor (CPU), the file {WithoutSuffix(NameOf(netID))}{CPU_SUFFIX}{CNETFile.EXTENSION} is needed.");
      }

      CNETProcessorPool pool = new(file, numThreads);
      NNEvaluatorCNET evaluator;
      try
      {
        ConsoleUtils.WriteLineColored(ConsoleColor.Green, $"[CNET]: loaded {Path.GetFileName(fileName)}: {file.NumParameters / 1E6:F1}M parameters");
        ConsoleUtils.WriteLineColored(ConsoleColor.Green, $"[CNET]: {pool.MeasureSpeed()}");
        evaluator = new NNEvaluatorCNET(fileName, pool, [0]);
      }
      catch
      {
        pool.Dispose();
        throw;
      }
      return Complete(evaluator, options);
    }


    /// <summary>
    /// Finds the file of a net, and checks that it is complete and of a kind which can be used.
    /// </summary>
    static string OpenFile(string netID, bool forProcessor, out CNETFile file)
    {
      string fileName = FindFile(netID, forProcessor);
      if (fileName == null)
      {
        string name = NameOf(netID);
        string other = WithoutSuffix(name) + (forProcessor ? GPU_SUFFIX : CPU_SUFFIX);
        throw new Exception($"File {string.Join(" or ", FileNames(netID, forProcessor))} not found (also looked in {CeresUserSettingsManager.Settings.DirCeresNetworks}). "
                          + (Locate(other + CNETFile.EXTENSION) != null ? $"{other}{CNETFile.EXTENSION} is only for {(forProcessor ? "graphics cards" : "processors")}. " : "")
                          + $"Engine type {ENGINE_TYPE} needs this file, which is made from the ONNX file of an int8 net; it cannot run the ONNX file itself.");
      }

      file = new(fileName);
      CheckBelongsToONNXFile(file);
      file.CheckContent();
      if (file.Input != ("squares_byte", 64 * TPGRecord.BYTES_PER_SQUARE_RECORD))
      {
        throw new Exception($"{fileName} has input {file.Input.Name} with {file.Input.Size} bytes per position, which is not supported.");
      }
      return fileName;
    }


    static NNEvaluatorCNET Complete(NNEvaluatorCNET evaluator, NNEvaluatorOptions options)
    {
      evaluator.Options = options;
      evaluator.ConverterToFlatFromTPG = (opts, o, f1) => TPGConvertersToFlat.ConvertToFlatTPGFromTPG(opts, o, f1.Span);
      evaluator.ConverterToFlat = (opts, o, history, squaresBytes, squares, legalMoveIndices)
        => TPGConvertersToFlat.ConvertToFlatTPG(opts, o, history, squaresBytes, squares, legalMoveIndices);

      // Now, so that it does not take time from the first search.
      try
      {
        evaluator.UpdateActionTemperature();
      }
      catch
      {
        evaluator.Shutdown();
        throw;
      }
      return evaluator;
    }


    /// <summary>
    /// Returns the file which is used for a net on a graphics card or on the processor, or null if there is none.
    /// </summary>
    /// <param name="netID">name of the net or its ONNX or .cnet file, with or without directory</param>
    /// <param name="forProcessor"></param>
    public static string FindFile(string netID, bool forProcessor) => FileNames(netID, forProcessor).Select(Locate).FirstOrDefault(f => f != null);


    /// <summary>
    /// The ID with which the file of a net for this kind of device can be downloaded if there is none on this computer, otherwise null.
    /// </summary>
    internal static string MissingFile(string netID, bool forProcessor)
    {
      bool isExact = netID.EndsWith(CNETFile.EXTENSION, StringComparison.OrdinalIgnoreCase);
      return isExact || FindFile(netID, forProcessor) != null ? null : WithoutSuffix(NameOf(netID)) + (forProcessor ? CPU_SUFFIX : GPU_SUFFIX);
    }


    /// <summary>
    /// Checks that a file is complete and made for this kind of device. Returns a checksum of the ONNX file from which it was made.
    /// </summary>
    public static string CheckFile(string fileName, bool forProcessor)
    {
      CNETFile file = new(fileName);
      file.CheckContent();
      if (forProcessor ? file.ProcessorConstantsBytes == 0 : !file.HasKernels)
      {
        throw new Exception($"{fileName} is not a file for {(forProcessor ? "processors" : "graphics cards")}.");
      }
      return file.ONNXFileChecksum;
    }


    /// <summary>
    /// The possible names of the file of a net, the best one first: the file for this kind of device, then the one with the name of the net.
    /// A name with the extension .cnet means exactly this file.
    /// </summary>
    static string[] FileNames(string netID, bool forProcessor)
    {
      string name = NameOf(netID);
      string suffix = forProcessor ? CPU_SUFFIX : GPU_SUFFIX;
      bool isExact = netID.EndsWith(CNETFile.EXTENSION, StringComparison.OrdinalIgnoreCase) || name.EndsWith(suffix, StringComparison.OrdinalIgnoreCase);
      return isExact ? [name + CNETFile.EXTENSION] : [name + suffix + CNETFile.EXTENSION, name + CNETFile.EXTENSION];
    }


    /// <summary>
    /// The name of a net without the extension of its file.
    /// </summary>
    static string NameOf(string netID)
    {
      string extension = new[] { CNETFile.EXTENSION, ".onnx" }.FirstOrDefault(e => netID.EndsWith(e, StringComparison.OrdinalIgnoreCase));
      return netID[..^(extension?.Length ?? 0)];
    }


    static string WithoutSuffix(string name)
    {
      string suffix = new[] { GPU_SUFFIX, CPU_SUFFIX }.FirstOrDefault(s => name.EndsWith(s, StringComparison.OrdinalIgnoreCase));
      return name[..^(suffix?.Length ?? 0)];
    }


    /// <summary>
    /// Looks for a file as it is named, then in the directory of the Ceres nets.
    /// </summary>
    static string Locate(string name)
    {
      string directory = CeresUserSettingsManager.Settings.DirCeresNetworks;
      return new[] { name, string.IsNullOrEmpty(directory) ? null : Path.Combine(directory, name) }.FirstOrDefault(File.Exists);
    }


    /// <summary>
    /// Nets are identified by their names. If an ONNX file of the same name is present, it has to be the one from which the .cnet file
    /// was made, otherwise the two engines would silently evaluate different nets. (The size is compared, which takes no time.)
    ///
    /// The ONNX file which belongs to NET-GPU.cnet and NET-CPU.cnet is NET.onnx. It may also be another version of the net, for example
    /// the one in FP16 from which the int8 net was made. This is known only if it has the name of the file from which they were made.
    /// </summary>
    static void CheckBelongsToONNXFile(CNETFile file)
    {
      string name = Path.ChangeExtension(file.FileName, null);
      string onnxFileName = WithoutSuffix(name) + ".onnx";
      if (!File.Exists(onnxFileName) || (onnxFileName != name + ".onnx" && !Path.GetFileName(onnxFileName).Equals(file.ONNXFileName, StringComparison.OrdinalIgnoreCase)))
      {
        return;
      }

      using FileStream onnxFile = File.OpenRead(onnxFileName); // (FileInfo.Length would be wrong for a symbolic link)
      if (onnxFile.Length != file.ONNXFileBytes)
      {
        throw new Exception($"{file.FileName} was made from another net than {Path.GetFileName(onnxFileName)}: from {file.ONNXFileName} with {file.ONNXFileBytes} bytes, "
                          + $"but the ONNX file beside it has {onnxFile.Length} bytes.");
      }
    }


    /// <inheritdoc/>
    public override string ToString() => $"<NNEvaluatorCNET {(onProcessor ? "CPU" : $"GPU {string.Join(",", GpuIDs)}")} {Path.GetFileName(ONNXFileName)} {description}>";
  }
}
