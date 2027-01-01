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
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;

using Microsoft.Win32.SafeHandles;

#endregion

namespace Ceres.Chess.NNBackends.CNET
{
  /// <summary>
  /// A .cnet file: everything that is needed to run one int8 Ceres net on an NVIDIA GPU without TensorRT. It has the weights in
  /// the order in which the kernels read them, the kernels themselves, compiled for several GPU architectures, and the
  /// plan how to run them (see CNETPlan). Written by scripts/convert.py of the CeresNetCUDA project from the ONNX file of the net.
  ///
  /// It can also have the weights for the processor (CPU), or only these. The code for processors is part of
  /// Ceres (see CNETProcessor).
  ///
  /// Layout: "CNETCUDA", 4 bytes length of the header, 4 bytes format number, header (JSON), and from the next
  /// multiple of 4096 on the content, to which all offsets refer.
  /// </summary>
  public sealed class CNETFile
  {
    /// <summary>
    /// File name extension of these files.
    /// </summary>
    public const string EXTENSION = ".cnet";

    /// <summary>
    /// The formats which this class reads. (1 and 2 had no plan. In format 4 a plan may have launches with 0 blocks, which are left out.)
    /// </summary>
    public const int FIRST_FORMAT = 3, LAST_FORMAT = 4;

    const int ALIGNMENT = 4096;

    /// <summary>
    /// Full name of the file.
    /// </summary>
    public readonly string FileName;

    /// <summary>
    /// Name (without directory), size and SHA-256 checksum of the ONNX file from which this file was made.
    /// </summary>
    public readonly string ONNXFileName;
    public readonly long ONNXFileBytes;
    public readonly string ONNXFileChecksum;

    /// <summary>
    /// The input of the net: name and number of bytes per position.
    /// </summary>
    public readonly (string Name, int Size) Input;

    /// <summary>
    /// The outputs of the net: names and number of FP16 values per position.
    /// </summary>
    public readonly (string Name, int Size)[] Outputs;

    /// <summary>
    /// Number of parameters of the net, or 0 if the file does not say it.
    /// </summary>
    public readonly long NumParameters;

    /// <summary>
    /// Note that the converter calibrated the action head (see ActionTemperatureCalibrator), or null.
    /// </summary>
    public readonly string ActionCalibration;

    /// <summary>
    /// Size of the weights for the processor (CPU), or 0 if the file has none.
    /// </summary>
    public readonly long ProcessorConstantsBytes;

    /// <summary>
    /// Version of the weights for the processor (see CNETProcessorNet).
    /// </summary>
    public readonly int ProcessorConstantsVersion;

    readonly long processorConstantsOffset;
    readonly long contentOffset;
    readonly string checksum;
    readonly Dictionary<string, CNETPlan> plans;
    readonly Dictionary<int, (string Plan, Dictionary<string, (long Offset, int Bytes)> Modules)> architectures;


    /// <summary>
    /// Reads the header of a file.
    /// </summary>
    public CNETFile(string fileName)
    {
      FileName = fileName;

      using FileStream stream = new(fileName, FileMode.Open, FileAccess.Read, FileShare.Read);
      byte[] start = new byte[16];
      if (stream.ReadAtLeast(start, start.Length, throwOnEndOfStream: false) < start.Length || !start.AsSpan(0, 8).SequenceEqual("CNETCUDA"u8))
      {
        throw new Exception($"{fileName} is not a {EXTENSION} net file.");
      }

      int format = BitConverter.ToInt32(start, 12);
      if (format is < FIRST_FORMAT or > LAST_FORMAT)
      {
        throw new Exception(fileName + (format > LAST_FORMAT ? " needs a newer version of Ceres" : " was made for an earlier version of this engine, please replace it by a newer file of the same net")
                          + $" (it has file format {format}, this version of Ceres reads formats {FIRST_FORMAT} to {LAST_FORMAT}).");
      }

      int headerBytes = BitConverter.ToInt32(start, 8);
      if (headerBytes <= 0 || start.Length + (long)headerBytes > stream.Length)
      {
        throw new Exception($"{fileName} is damaged or not complete (a header of {headerBytes} bytes in a file of {stream.Length} bytes).");
      }
      byte[] header = new byte[headerBytes];
      stream.ReadExactly(header);
      using JsonDocument document = ParseHeader(header, fileName);
      JsonElement root = document.RootElement;

      contentOffset = (16L + header.Length + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
      JsonElement content = root.GetProperty("content");
      checksum = content.TryGetProperty("sha256", out JsonElement sha256) ? sha256.GetString() : null;
      long size = contentOffset + content.GetProperty("bytes").GetInt64();
      if (stream.Length != size)
      {
        throw new Exception($"{fileName} is not complete ({stream.Length} bytes instead of {size}).");
      }

      JsonElement onnx = root.GetProperty("onnx");
      ONNXFileName = onnx.GetProperty("file").GetString();
      ONNXFileBytes = onnx.GetProperty("bytes").GetInt64();
      ONNXFileChecksum = onnx.TryGetProperty("sha256", out JsonElement onnxChecksum) ? onnxChecksum.GetString() : null;
      Input = Tensor(root.GetProperty("input"));
      Outputs = root.GetProperty("outputs").EnumerateArray().Select(Tensor).ToArray();
      NumParameters = root.TryGetProperty("parameters", out JsonElement parameters) ? parameters.GetInt64() : 0;
      ActionCalibration = root.TryGetProperty("action_calibration", out JsonElement calibration) ? calibration.ToString() : null;
      if (root.TryGetProperty("processor", out JsonElement processor))
      {
        (processorConstantsOffset, ProcessorConstantsBytes) = (processor.GetProperty("offset").GetInt64(), processor.GetProperty("bytes").GetInt64());
        ProcessorConstantsVersion = processor.GetProperty("version").GetInt32();
      }
      plans = root.GetProperty("plans").EnumerateObject().ToDictionary(p => p.Name, p => new CNETPlan(p.Value));
      architectures = root.GetProperty("architectures").EnumerateObject().ToDictionary(
        a => int.Parse(a.Name),
        a => (a.Value.GetProperty("plan").GetString(),
              a.Value.GetProperty("modules").EnumerateObject().ToDictionary(m => m.Name, m => (m.Value[0].GetInt64(), m.Value[1].GetInt32()))));

      static (string, int) Tensor(JsonElement e) => (e[0].GetString(), e[1].GetInt32());
    }


    static JsonDocument ParseHeader(byte[] header, string fileName)
    {
      try
      {
        return JsonDocument.Parse(header);
      }
      catch (JsonException e)
      {
        throw new Exception($"{fileName} is damaged: its header cannot be read ({e.Message}).", e);
      }
    }


    /// <summary>
    /// Checksum of the content (weights and kernels), or null if the file has none.
    /// </summary>
    public string Checksum => checksum;


    /// <summary>
    /// Files whose content was found to be right: name, size and time of the last change.
    /// </summary>
    static readonly ConcurrentDictionary<(string, long, DateTime), bool> checkedFiles = new();

    /// <summary>
    /// Compares the content with its checksum, so that a file which was not copied completely cannot silently give wrong results.
    /// This is done once for each file in a process, and takes about a tenth of a second.
    /// </summary>
    public void CheckContent()
    {
      using FileStream stream = new(FileName, FileMode.Open, FileAccess.Read, FileShare.Read);
      var key = (Path.GetFullPath(FileName), stream.Length, File.GetLastWriteTimeUtc(FileName));
      if (string.IsNullOrEmpty(checksum) || checkedFiles.ContainsKey(key))
      {
        return;
      }

      stream.Position = contentOffset;
      if (!checksum.Equals(Convert.ToHexString(SHA256.HashData(stream)), StringComparison.OrdinalIgnoreCase))
      {
        throw new Exception($"{FileName} is damaged: its content does not match its checksum. Please copy or make the file again.");
      }
      checkedFiles[key] = true;
    }


    /// <summary>
    /// If the file can be used on graphics cards.
    /// </summary>
    public bool HasKernels => architectures.Count > 0;

    /// <summary>
    /// Compute capabilities for which the file has kernels, for example "12.0, 9.0".
    /// </summary>
    public string ArchitecturesDescription => architectures.Count > 0 ? string.Join(", ", architectures.Keys.Select(Describe))
                                                                      : "processors (device CPU:0#CNET)";

    internal static string Describe(int architecture) => $"{architecture / 10}.{architecture % 10}";


    /// <summary>
    /// The kernels to use on a device of the given compute capability (120 means 12.0): those compiled for exactly this one
    /// or for the next lower one of the same generation. Null if there are none.
    /// </summary>
    internal int? ArchitectureFor(int capability)
      => architectures.Keys.Where(a => a <= capability && a / 10 == capability / 10).Select(a => (int?)a).Max();


    /// <summary>
    /// How the net is run on an architecture.
    /// </summary>
    internal CNETPlan Plan(int architecture) => plans[architectures[architecture].Plan];


    /// <summary>
    /// A compiled module (cubin).
    /// </summary>
    internal byte[] Module(int architecture, string module)
    {
      (long offset, int bytes) = architectures[architecture].Modules[module];
      byte[] image = new byte[bytes];
      Read(offset, image);
      return image;
    }


    /// <summary>
    /// Reads the weights for the processor.
    /// </summary>
    internal void ReadProcessorConstants(Span<byte> destination) => Read(processorConstantsOffset, destination);


    /// <summary>
    /// Reads a part of the content.
    /// </summary>
    internal void Read(long offset, Span<byte> destination)
    {
      using SafeFileHandle handle = File.OpenHandle(FileName);
      while (destination.Length > 0)
      {
        int count = RandomAccess.Read(handle, destination, contentOffset + offset);
        if (count == 0)
        {
          throw new EndOfStreamException(FileName);
        }
        offset += count;
        destination = destination[count..];
      }
    }
  }
}
