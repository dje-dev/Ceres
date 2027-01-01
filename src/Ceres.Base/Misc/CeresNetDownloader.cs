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
using Spectre.Console;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using System.IO.Compression;
using System.Diagnostics;
using System.Text.RegularExpressions;
using Ceres.Base.Benchmarking;
using Ceres.Base.Misc;


#endregion

namespace Ceres.Base.Misc
{
  /// <summary>
  /// Manages downloading of CeresNets from the CeresNets GitHub repository.
  ///
  /// The release of a net has a file {ID}.zip with the net in ONNX format. It may also have files for the engine CNET, which are
  /// different for graphics cards and processors: {ID}-GPU.zip and {ID}-CPU.zip, with {ID}-GPU.cnet and {ID}-CPU.cnet.
  /// These are requested with this end of the ID, for example "C1-640-34-I8-CPU".
  /// </summary>
  public class CeresNetDownloader
  {
    /// <summary>
    /// URL for downloading CeresNets from the CeresNets GitHub repository, unless the environment variable names another
    /// server with the same structure (a mirror, or one for tests).
    /// </summary>
    const string CERES_SOURCE_URL = @"https://github.com/dje-dev/CeresNets/releases/download/";
    const string SOURCE_URL_VARIABLE = "CERES_NETS_URL";

    /// <summary>
    /// Ends of the IDs of files for the engine CNET.
    /// </summary>
    public const string GPU_SUFFIX = "-GPU", CPU_SUFFIX = "-CPU";

    /// <summary>
    /// Only one download at a time in this process, so that evaluators which are built in parallel do not all fetch the same net.
    /// </summary>
    static readonly object downloadLockObj = new();

    /// <summary>
    /// If user requests cancellation with Ctrl-C.
    /// </summary>
    bool shouldCancel = false;

    /// <summary>
    /// HttpClient used for downloading CeresNets.
    /// </summary>
    HttpClient client = new HttpClient(new SocketsHttpHandler() { ConnectTimeout = TimeSpan.FromSeconds(15) });


    /// <summary>
    /// Test method to download one of the small Ceres nets.
    /// </summary>
    public static void Test()
    {
      string CERES_NET_DIR = @"e:\cout\pubnets";
      string CERES_NET_ID = "C1-256-10";

      using (new TimingBlock("download"))
      {
        CeresNetDownloader downloader = new CeresNetDownloader();
        downloader.DownloadCeresNetIfNeeded(CERES_NET_ID, CERES_NET_DIR, false);
        Console.WriteLine($"uci info auto-downloaded {CERES_NET_ID} from CeresNets repository into {CERES_NET_DIR}");

      }

      System.Environment.Exit(3);
    }


    /// <summary>
    /// If this could be the ID of a published net (such as C1-640-34-I8), so that it is worth asking for it.
    /// </summary>
    public static bool IsPossibleID(string ceresNetID) => Regex.IsMatch(ceresNetID, @"^C[0-9]+-[A-Za-z0-9._-]+$", RegexOptions.IgnoreCase);


    /// <summary>
    /// Downloads a CeresNet from the CeresNets GitHub repository 
    /// if it is not already present in the specified directory.
    /// </summary>
    /// <param name="ceresNetID">ID of the net, for the engine CNET with the end -GPU or -CPU</param>
    /// <param name="ceresNetDirectory"></param>
    /// <returns>if the file was there already, and its name (null if it could not be downloaded)</returns>
    /// <exception cref="Exception"></exception>
    public (bool alreadyDownloaded, string fullNetworkPath) DownloadCeresNetIfNeeded(string ceresNetID, string ceresNetDirectory, bool uciMessagesOnly)
    {
      if (!Directory.Exists(ceresNetDirectory))
      {
        throw new Exception($"CeresNetDir does not exist ({ceresNetDirectory})");
      }

      string extension = HasEnd(ceresNetID, GPU_SUFFIX) || HasEnd(ceresNetID, CPU_SUFFIX) ? ".cnet" : ".onnx";
      string targetFileName = Path.Combine(ceresNetDirectory, ceresNetID);
      if (!HasEnd(targetFileName, extension))
      {
        targetFileName += extension;
      }

      lock (downloadLockObj)
      {
        if (File.Exists(targetFileName))
        {
          return (true, targetFileName);
        }

        if (uciMessagesOnly)
        {
          Console.WriteLine($"uci info begin auto-download of {ceresNetID} from CeresNets repository into {ceresNetDirectory}");
        }

        return (false, DoDownloadNet(ceresNetID, extension, ceresNetDirectory, targetFileName, uciMessagesOnly));
      }
    }


    static bool HasEnd(string id, string end) => id.EndsWith(end, StringComparison.OrdinalIgnoreCase);


    /// <summary>
    /// Performs the download and unpacking of the CeresNet. Returns the name of the file, or null if this failed.
    /// The file gets its name only when it is complete and checked.
    /// </summary>
    private string DoDownloadNet(string ceresNetID, string extension, string ceresNetDirectory, string targetFileName, bool uciMessagesOnly)
    {
      // Ceres nets always uppercase (GitHub download is Linux-based and case-sensitive).
      ceresNetID = (HasEnd(ceresNetID, extension) ? ceresNetID[..^extension.Length] : ceresNetID).ToUpper();
      string release = extension == ".cnet" ? ceresNetID[..^GPU_SUFFIX.Length] : ceresNetID;
      string sourceURL = System.Environment.GetEnvironmentVariable(SOURCE_URL_VARIABLE);
      sourceURL = string.IsNullOrEmpty(sourceURL) ? CERES_SOURCE_URL : sourceURL.TrimEnd('/') + "/";

      IAnsiConsole console = uciMessagesOnly ? null : AnsiConsole.Console;

      // Allow user to cancel download with Ctrl-C.
      ConsoleCancelEventHandler cancel = (sender, e) => shouldCancel = true;
      Console.CancelKeyPress += cancel;

      string tempDirectory = Directory.CreateTempSubdirectory().FullName;
      string partFileName = $"{targetFileName}.{System.Environment.ProcessId}.part"; // beside the target, so that it only has to be renamed

      try
      {
        string zipFileName = DownloadFile(ceresNetID, ceresNetDirectory, $"{sourceURL}{release}/{ceresNetID}.zip", tempDirectory, console);
        if (shouldCancel)
        {
          ConsoleUtils.WriteLineColored(ConsoleColor.Red, "Download cancelled.");
          return null;
        }

        using (ZipArchive zip = ZipFile.OpenRead(zipFileName))
        {
          ZipArchiveEntry entry = zip.GetEntry(ceresNetID + extension) ?? throw new IOException($"{ceresNetID}.zip does not contain {ceresNetID}{extension}");
          entry.ExtractToFile(partFileName, overwrite: true);
          if (new FileInfo(partFileName).Length != entry.Length || CRC32(partFileName) != entry.Crc32)
          {
            throw new IOException($"{ceresNetID}{extension} was damaged during the download");
          }
        }

        // (Another process may have downloaded the same file in the meantime.)
        if (!File.Exists(targetFileName))
        {
          File.Move(partFileName, targetFileName);
        }
        return targetFileName;
      }
      catch (Exception ex)
      {
        if (console != null)
        {
          console.WriteException(ex);
        }
        else
        {
          Console.WriteLine($"uci info error downloading {ceresNetID} into {ceresNetDirectory}: {ex.GetBaseException().Message}");
        }
        return null;
      }
      finally
      {
        // Clean up temp directory.
        File.Delete(partFileName);
        foreach (string filePath in Directory.GetFiles(tempDirectory))
        {
          File.Delete(filePath);
        }
        Directory.Delete(tempDirectory);

        Console.CancelKeyPress -= cancel;
      }
    }


    /// <summary>
    /// Checksum as in zip files (which .NET does not compare when it unpacks a file).
    /// </summary>
    static uint CRC32(string fileName)
    {
      const uint POLYNOMIAL = 0xEDB88320;

      uint[] table = new uint[256];
      for (uint i = 0; i < table.Length; i++)
      {
        table[i] = i;
        for (int bit = 0; bit < 8; bit++)
        {
          table[i] = (table[i] >> 1) ^ ((table[i] & 1) * POLYNOMIAL);
        }
      }

      uint crc = uint.MaxValue;
      byte[] buffer = new byte[1 << 20];
      using FileStream stream = File.OpenRead(fileName);
      int count;
      while ((count = stream.Read(buffer)) > 0)
      {
        foreach (byte b in buffer.AsSpan(0, count))
        {
          crc = (crc >> 8) ^ table[(byte)crc ^ b];
        }
      }
      return ~crc;
    }


    /// <summary>
    /// Downloads a zip file from the specified URL to the specified directory, and returns its name.
    /// </summary>
    /// <param name="downloadID"></param>
    /// <param name="targetDirectory"></param>
    /// <param name="fileUrl"></param>
    /// <param name="directoryPath"></param>
    /// <param name="console"></param>
    /// <returns></returns>
    string DownloadFile(string downloadID, string targetDirectory, string fileUrl, string directoryPath, IAnsiConsole console)
    {
      string localFilePath = Path.Combine(directoryPath, Path.GetFileName(fileUrl));
      using HttpResponseMessage response = client.GetAsync(fileUrl, HttpCompletionOption.ResponseHeadersRead).Result;

      // Surface HTTP errors (e.g. 404 from a wrong/case-mismatched release tag) before they
      // get written to disk and re-emerge as a confusing "Central Directory corrupt" zip error.
      if (!response.IsSuccessStatusCode)
      {
        throw new IOException($"HTTP {(int)response.StatusCode} {response.ReasonPhrase} downloading {fileUrl}");
      }

      long totalBytes = response.Content.Headers.ContentLength ?? 0;

      void DoDownload(string localFilePath, HttpResponseMessage response, ProgressTask task)
      {
        using (Stream stream = response.Content.ReadAsStream())
        using (FileStream fileStream = new FileStream(localFilePath, FileMode.Create))
        {
          const double SECONDS_BETWEEN_MESSAGES = 10;
          const int MAX_SECONDS_WITHOUT_DATA = 30;

          byte[] buffer = new byte[1024 * 64];
          using CancellationTokenSource noData = new();

          // A connection can stop without being closed, and would then be waited for without end.
          int ReadNext()
          {
            noData.CancelAfter(TimeSpan.FromSeconds(MAX_SECONDS_WITHOUT_DATA)); // (starts again with every block)
            try
            {
              return stream.ReadAsync(buffer, noData.Token).AsTask().GetAwaiter().GetResult();
            }
            catch (OperationCanceledException)
            {
              throw new IOException($"No data for {MAX_SECONDS_WITHOUT_DATA} seconds");
            }
          }

          int bytesRead;
          long lastMessage = Stopwatch.GetTimestamp();
          while (!shouldCancel && (bytesRead = ReadNext()) > 0)
          {
            fileStream.Write(buffer, 0, bytesRead);
            task?.Increment(bytesRead);
            if (task == null && Stopwatch.GetElapsedTime(lastMessage).TotalSeconds > SECONDS_BETWEEN_MESSAGES)
            {
              Console.WriteLine($"uci info downloaded {fileStream.Position / 1E6:F0} of {totalBytes / 1E6:F0} MB of {downloadID}");
              lastMessage = Stopwatch.GetTimestamp();
            }
          }
        }
      }

      if (console == null)
      {
        DoDownload(localFilePath, response, null);
      }
      else
      {
        console.Progress()
            .AutoClear(false)
            .Start(ctx =>
            {
              float sizeMB = MathF.Round(totalBytes / (1024 * 1024), 1);
              ProgressTask task = ctx.AddTask($"[green]Downloading {downloadID} ({sizeMB:F1} mb) to {targetDirectory}  [/]", new ProgressTaskSettings { MaxValue = totalBytes });
              DoDownload(localFilePath, response, task);
            });
      }

      if (!shouldCancel)
      {
        VerifyDownloadedZip(localFilePath, totalBytes, fileUrl);
      }

      return localFilePath;
    }


    /// <summary>
    /// Confirms the file on disk is a plausible zip: matches Content-Length (when known)
    /// and starts with the PK\x03\x04 local-file-header signature. Catches the case where
    /// a redirect/proxy/error page was silently written to disk in place of the real asset.
    /// </summary>
    static void VerifyDownloadedZip(string localFilePath, long expectedBytes, string fileUrl)
    {
      long actualBytes = new FileInfo(localFilePath).Length;
      if (expectedBytes > 0 && actualBytes != expectedBytes)
      {
        throw new IOException($"Truncated download of {fileUrl}: expected {expectedBytes} bytes, got {actualBytes}");
      }

      // Smallest legal zip is 22 bytes (empty archive's End-of-Central-Directory record);
      // a real asset will be much larger, so anything tiny here is an error page or redirect body.
      if (actualBytes < 22)
      {
        throw new IOException($"Download of {fileUrl} produced a {actualBytes}-byte file (not a zip)");
      }

      Span<byte> magic = stackalloc byte[4];
      using (FileStream fs = new FileStream(localFilePath, FileMode.Open, FileAccess.Read, FileShare.Read))
      {
        if (fs.Read(magic) != 4 || magic[0] != 0x50 || magic[1] != 0x4B || magic[2] != 0x03 || magic[3] != 0x04)
        {
          throw new IOException($"Download of {fileUrl} is not a zip file (missing PK\\x03\\x04 header)");
        }
      }
    }

    async Task<string> DownloadInfoFile(string infoUrl, IAnsiConsole console)
    {
      HttpResponseMessage response = await client.GetAsync(infoUrl);
      string content = await response.Content.ReadAsStringAsync();
      console.WriteLine(content);
      return content;
    }
  }
}
