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

    readonly string description;

    /// <summary>
    /// Largest number of positions the engine computes in one run, or 0 with several GPUs: these divide a
    /// batch according to their measured speeds, therefore no size of a batch gives each of them full
    /// runs.
    /// </summary>
    readonly int runSize;

    /// <summary>
    /// The engine computes a batch in runs of up to two positions per SM. A partly filled run takes
    /// almost as long as a full one, therefore the nearest number of full runs is preferred (none for
    /// much less than one run).
    /// </summary>
    public override int EfficientBatchSize(int numPositions, int maxPositions)
    {
      const float MIN_FRACTION_FIRST_RUN = 0.4f;
      if (runSize == 0 || numPositions < MIN_FRACTION_FIRST_RUN * runSize)
      {
        return 0;
      }

      int numRuns = Math.Max(1, (int)MathF.Round((float)numPositions / runSize));
      return Math.Max(0, Math.Min(numRuns, maxPositions / runSize)) * runSize;
    }


    NNEvaluatorCNET(string fileName, INNEnginePool pool, int[] gpuIDs)
      : base(fileName, ONNXNetExecutor.NetTypeEnum.TPG, EnginePoolMode.Exact, WarmupBatchSizes(pool), null,
             gpuIDs: gpuIDs, softMaxBatchSize: MAX_BATCH_SIZE, enginePool: pool)
    {
      description = pool.ToString();
      runSize = pool is CNETEnginePool ? pool.MaxEngineBatchSize : 0;
    }


    /// <summary>
    /// Batch sizes with which the evaluator measures how fast it is. (The engine is not limited to them.)
    /// </summary>
    static int[] WarmupBatchSizes(INNEnginePool pool) => new[] { 8, pool.MaxEngineBatchSize }.Distinct().Order().ToArray();


    /// <summary>
    /// Builds an evaluator.
    /// </summary>
    /// <param name="netID">name of the net or its ONNX or .cnet file, with or without directory</param>
    /// <param name="gpuIDs">CUDA device indices</param>
    /// <param name="options"></param>
    /// <param name="fractions">if not null, the share of each GPU; otherwise shares are according to measured speed</param>
    public static NNEvaluatorCNET BuildEvaluator(string netID, int[] gpuIDs, NNEvaluatorOptions options, double[] fractions = null)
    {
      string fileName = FindFile(netID);
      CNETFile file = new(fileName);
      CheckBelongsToONNXFile(file);
      file.CheckContent();
      if (file.Input != ("squares_byte", 64 * TPGRecord.BYTES_PER_SQUARE_RECORD))
      {
        throw new Exception($"{fileName} has input {file.Input.Name} with {file.Input.Size} bytes per position, which is not supported.");
      }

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


    static string FindFile(string netID)
    {
      string stem = netID;
      foreach (string extension in new[] { CNETFile.EXTENSION, ".onnx" })
      {
        if (stem.EndsWith(extension, StringComparison.OrdinalIgnoreCase))
        {
          stem = stem[..^extension.Length];
          break;
        }
      }

      string name = stem + CNETFile.EXTENSION;
      string directory = CeresUserSettingsManager.Settings.DirCeresNetworks;
      return new[] { name, string.IsNullOrEmpty(directory) ? null : Path.Combine(directory, name) }.FirstOrDefault(File.Exists)
        ?? throw new Exception($"File {name} not found (also looked in {directory}). Engine type {ENGINE_TYPE} needs this file, "
                             + "which is made from the ONNX file of an int8 net; it cannot run the ONNX file itself.");
    }


    /// <summary>
    /// Nets are identified by their names. If an ONNX file of the same name is present, it has to be the one from which the .cnet file
    /// was made, otherwise the two engines would silently evaluate different nets. (The size is compared, which takes no time.)
    /// </summary>
    static void CheckBelongsToONNXFile(CNETFile file)
    {
      string onnxFileName = Path.ChangeExtension(file.FileName, ".onnx");
      if (!File.Exists(onnxFileName))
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
    public override string ToString() => $"<NNEvaluatorCNET GPU {string.Join(",", GpuIDs)} {Path.GetFileName(ONNXFileName)} {description}>";
  }
}
