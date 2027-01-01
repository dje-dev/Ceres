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

using System.Collections.Generic;
using System.IO;
using System.Linq;

using Ceres.Base.Misc;
using Ceres.Chess.NNEvaluators.CNET;
using Ceres.Chess.NNEvaluators.Defs;
using Ceres.Chess.UserSettings;

#endregion

namespace Ceres.Chess.NNEvaluators
{
  /// <summary>
  /// Fetches published Ceres nets which are missing on this computer from the CeresNets repository, in the form the devices need:
  /// an ONNX file, or for the engine CNET the file for graphics cards or the one for processors.
  /// </summary>
  public static class CeresNetAutoDownload
  {
    /// <summary>
    /// Downloads the files which are needed to evaluate the nets on the devices, as far as they are missing. Other nets than published
    /// ones are not asked for. Returns false if a download failed.
    /// </summary>
    /// <param name="nets"></param>
    /// <param name="devices">(those of other computers are ignored, because the nets are needed there)</param>
    public static bool DownloadMissing(IEnumerable<NNEvaluatorNetDef> nets, IEnumerable<NNEvaluatorDeviceDef> devices)
    {
      NNEvaluatorDeviceDef[] localDevices = devices.Where(d => d.RemoteHost == null).ToArray();
      string directory = CeresUserSettingsManager.Settings.DirCeresNetworks ?? ".";
      bool good = true;
      foreach (string fileID in nets.Where(n => n.Type == NNEvaluatorType.Ceres)
                                    .SelectMany(n => localDevices.Select(d => MissingFile(n.NetworkID, d)))
                                    .Where(id => id != null && CeresNetDownloader.IsPossibleID(id)).Distinct())
      {
        good &= new CeresNetDownloader().DownloadCeresNetIfNeeded(fileID, directory, true).fullNetworkPath != null;
      }
      return good;
    }


    /// <summary>
    /// The ID of the file which a device needs for a net if there is none on this computer, otherwise null.
    /// </summary>
    static string MissingFile(string netID, NNEvaluatorDeviceDef device)
    {
      if (device.IsCNET)
      {
        return NNEvaluatorCNET.MissingFile(netID, forProcessor: device.Type == NNDeviceType.CPU);
      }

      string directory = CeresUserSettingsManager.Settings.DirCeresNetworks ?? ".";
      bool isThere = new[] { netID, netID + ".onnx" }.Any(name => File.Exists(name) || File.Exists(Path.Combine(directory, name)));
      return isThere ? null : netID;
    }
  }
}
