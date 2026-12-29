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
using System.Linq;

using Ceres.Base.Misc;
using Ceres.Chess.PositionEvalCaching;
using Chess.Ceres.NNEvaluators;
using Ceres.Chess.NNEvaluators.Specifications;

#endregion

namespace Ceres.Chess.NNEvaluators.Defs
{
  /// <summary>
  /// Defines all of the characteristics of a neural network evaluator which 
  /// such as the underlying network(s) and the devices on which the evaluation will run.
  /// 
  /// This definition can be used to create an NNEvaluator 
  /// (for example, by using NNEvaluatorBuilder).
  /// </summary>
  [Serializable]
  public sealed class NNEvaluatorDef // sealed because the Clone method might not work if derived from
  {
    /// <summary>
    /// Default minimum batch size before a batch can be 
    /// possibly split over multiple evaluators.
    /// </summary>
    const int DEFAULT_MIN_SPLIT_POSITIONS = 16;

    /// <summary>
    /// Array of devices used for the evaluation.
    /// (Not readonly because TrySetDevices may replace the array when the definition
    /// is re-targeted to a device slot having a different number of devices.)
    /// </summary>
    public (NNEvaluatorDeviceDef Device, float Fraction)[] Devices;

    /// <summary>
    /// Method used to combine (possibly) multiple devices.
    /// </summary>
    public NNEvaluatorDeviceComboType DeviceCombo = NNEvaluatorDeviceComboType.Single;

    /// <summary>
    /// Array of networks to be used for the evaluation, with corresponding
    /// weights of their value, policy, MLH, UNC heads in the overall evaluator.
    /// </summary>
    public readonly (NNEvaluatorNetDef Net, float WeightValue, float WeightValue2, float WeightPolicy, float WeightM, float WeightU, float WeightUPolicy)[] Nets;

    /// <summary>
    /// Method used to combine (possibly) multiple nets.
    /// </summary>
    public readonly NNEvaluatorNetComboType NetCombo = NNEvaluatorNetComboType.Single;

    /// <summary>
    /// For dynamic by position evaluators (where NetCombo == Dynamic) this function is called
    /// to determine which evaluator to use for a given position.
    /// </summary>
    public NNEvaluatorDynamicByPos.DynamicEvaluatorIndexPredicate DynamicByPosPredicate = default;

    /// <summary>
    /// Minimum number of positions before a batch is possibly split over multiple devices.
    /// </summary>
    public int MinSplitNumPositions = DEFAULT_MIN_SPLIT_POSITIONS;

    /// <summary>
    /// If certain the supplemental (internal) layers should also be retrieved.
    /// </summary>
    public bool RetrieveSupplementalLayers = false;

    /// <summary>
    /// Optional string containing arbitrary additional options.
    /// </summary>
    public string OptionsString { get; set; }

    /// <summary>
    /// Optional description of the evaluator definition;
    /// </summary>
    public string Description;

    /// <summary>
    /// Optional evaluator-specific set of options.
    /// </summary>
    public NNEvaluatorOptions Options;


    /// <summary>
    /// Caching mode (if evaluations are saved to memory and/or disk).
    /// </summary>
    public PositionEvalCache.CacheMode CacheMode = PositionEvalCache.CacheMode.None;

    // TODO: move this to NNEvaluatorSet
    public PositionEvalCache PreloadedCache;

    /// <summary>
    /// If not null then all evaluators built from definitions
    /// having this same name are shared.
    /// </summary>
    public readonly string SharedName;

    /// <summary>
    /// Returns if the evaluator is shared (under a specified name).
    /// </summary>
    public bool IsShared => SharedName != null;


    public enum PositionTransformType { None, Mirror };

    /// <summary>
    /// Type of transformation (if any) to apply to position before evaluation.
    /// </summary>
    public PositionTransformType PositionTransform = PositionTransformType.None;

    public enum LocationType { Local, Remote };

    /// <summary>
    /// Type of evaluator to use (local or remot).
    /// </summary>
    public LocationType Location = LocationType.Local;

    //[NonSerialized]
    //public Func<SearchContext, int> DynamicNNSelectorFunc;

    public int NumDevices => Devices.Length;

    public string CacheFileName = "Ceres.cache.dat";

    /// <summary>
    /// Returns array of the indicies of the devices to be used for the evaluator.
    /// </summary>
    public int[] DeviceIndices
    {
      get
      {
        int[] ret = new int[Devices.Length];
        for (int i = 0; i < Devices.Length; i++)
        {
          ret[i] = Devices[i].Device.DeviceIndex;
        }
        return ret;
      }
    }

    // ..........................................................
    /// <summary>
    /// When hashing in cache, how many positions should be included in the hash.
    /// History planes are included as this value goes over 1.
    /// 
    /// Higher numbers produce more precise results (less false cache matches)
    /// but reduce the number of caching opportunities and therefore require more NN evaluations.
    /// 
    /// Testing shows that choosing 1 rather than 2 only very slightly decreases 
    /// play performance at fixed nodes, but significantly decreases overall runtime (by 10% to 20%).
    /// 
    /// Note that our hash function already includes en passant flags taken from the current position.
    /// </summary>
    public int NumCacheHashPositions = 1;

    /// <summary>
    /// The mode to be used for determining if the 50 move rule is 
    /// incorporated into the hash function (and therefore affects cache equality tests).
    /// </summary>
    public PositionMiscInfo.HashMove50Mode HashMode = PositionMiscInfo.HashMove50Mode.ValueBoolIfAbove98;


    /// <summary>
    /// Constructor for simple case of one net and one device.
    /// </summary>
    /// <param name="netDef"></param>
    /// <param name="deviceDef"></param>
    /// <param name="sharedName"></param>
    public NNEvaluatorDef(NNEvaluatorNetDef netDef,
                          NNEvaluatorDeviceDef deviceDef,
                          string optionsString,
                          string sharedName = null)
    {
      Nets = [(netDef, 1, 1, 1, 1, 1, 1)];
      Devices = [(deviceDef, 1)];
      OptionsString = optionsString;
      SharedName = sharedName;
      NetCombo = NNEvaluatorNetComboType.Single;
      DeviceCombo = NNEvaluatorDeviceComboType.Single;
    }


    /// <summary>
    /// Constructor.
    /// </summary>
    /// <param name="devices"></param>
    /// <param name="deviceCombo"></param>
    /// <param name="netCombo"></param>
    /// <param name="sharedName"></param>
    /// <param name="nets"></param>
    public NNEvaluatorDef(IEnumerable<(NNEvaluatorDeviceDef, float)> devices,
                          NNEvaluatorDeviceComboType deviceCombo, NNEvaluatorNetComboType netCombo,
                          string sharedName,
                          params (NNEvaluatorNetDef net, float weightValue, float weightValue2, float weightPolicy, float weightM, float uncertainty, float uncertaintyP)[] netDefs)
    {
      if (netDefs.Length == 0)
      {
        throw new Exception("Must have at least one net");
      }

      Devices = devices.ToArray();
      Nets = netDefs;
      DeviceCombo = deviceCombo;
      NetCombo = netCombo;
      SharedName = sharedName;
    }


    /// <summary>
    /// Constructor from single specified net (by network) and single device.
    /// </summary>
    /// <param name="netType"></param>
    /// <param name="networkID"></param>
    /// <param name="deviceType"></param>
    /// <param name="deviceIndex"></param>
    /// <param name="sharedName"></param>
    public NNEvaluatorDef(NNEvaluatorType netType,
                          string networkID,
                          NNDeviceType deviceType = NNDeviceType.GPU,
                          int deviceIndex = 0,
                          string sharedName = null)
    {
      Devices = [(new NNEvaluatorDeviceDef(deviceType, deviceIndex), 1.0f)];
      Nets = [(new NNEvaluatorNetDef(networkID, netType, NNEvaluatorPrecision.FP16), 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)];
      DeviceCombo = NNEvaluatorDeviceComboType.Single;
      SharedName = sharedName;
    }



    /// <summary>
    /// Constructor from specified single net and device combo and devices.
    /// </summary>
    /// <param name="net"></param>
    /// <param name="deviceCombo"></param>
    /// <param name="sharedName"></param>
    /// <param name="deviceDefs"></param>
    public NNEvaluatorDef(NNEvaluatorNetDef net,
                          NNEvaluatorDeviceComboType deviceCombo,
                          string sharedName,
                          params NNEvaluatorDeviceDef[] deviceDefs)
    {
      if (deviceDefs.Length == 0)
      {
        throw new Exception("Must have at least one device");
      }

      Devices = new (NNEvaluatorDeviceDef net, float fraction)[deviceDefs.Length];
      for (int i = 0; i < deviceDefs.Length; i++)
      {
        Devices[i] = new(deviceDefs[i], 1.0f / deviceDefs.Length);
      }

      Nets = [(net, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)];
      DeviceCombo = deviceCombo;
      SharedName = sharedName;
    }


    public NNEvaluatorDef(NNEvaluatorNetDef net,
                          string sharedName = null,
                          params (NNEvaluatorDeviceDef deviceDef, float fraction)[] deviceDefs)
    {
      if (deviceDefs.Length == 0)
      {
        throw new Exception("Must have at least one device");
      }

      Devices = deviceDefs.ToArray();
      Nets = [(net, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)];
      DeviceCombo = deviceDefs.Length == 0 ? NNEvaluatorDeviceComboType.Single : NNEvaluatorDeviceComboType.Pooled;
      SharedName = sharedName;
    }


    public NNEvaluatorDef(NNEvaluatorNetDef net,
                          NNEvaluatorDeviceComboType deviceCombo,
                          string sharedName,
                          params (NNEvaluatorDeviceDef deviceDef, float fraction)[] deviceDefs)
    {
      if (deviceDefs.Length == 0)
      {
        throw new Exception("Must have at least one device");
      }

      Devices = deviceDefs.ToArray();
      DeviceCombo = deviceCombo;

      Nets = [(net, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f)];
      NetCombo = NNEvaluatorNetComboType.Single;
      SharedName = sharedName;
    }


    /// <summary>
    /// Constructor for dynamic by position evaluator.  
    /// </summary>
    /// <param name="dynamicPosPredicate"></param>
    /// <param name="device"></param>
    /// <param name="optionsString"></param>
    /// <param name="sharedName"></param>
    /// <param name="netDefs"></param>
    public NNEvaluatorDef(NNEvaluatorDynamicByPos.DynamicEvaluatorIndexPredicate dynamicPosPredicate,
                          NNEvaluatorDeviceDef device,
                          string optionsString,
                          string sharedName,
                          params (NNEvaluatorNetDef netDef, float weightValue, float weightValue2, float weightPolicy, float weightM, float uncertainty, float uncertaintyP)[] netDefs)
      : this(NNEvaluatorNetComboType.DynamicByPos, device, optionsString, sharedName, netDefs)
    {
      DynamicByPosPredicate = dynamicPosPredicate;
    }



    public NNEvaluatorDef(NNEvaluatorNetComboType netCombo,
                          NNEvaluatorDeviceDef device,
                          string optionsString,
                          string sharedName,
                          params (NNEvaluatorNetDef netDef, float weightValue, float weightValue2, float weightPolicy, float weightM, float uncertainty, float uncertaintyP)[] netDefs)
    {
      if (netDefs.Length == 0)
      {
        throw new Exception("Must have at least one net");
      }

      NetCombo = netCombo;
      Nets = netDefs;

      DeviceCombo = NNEvaluatorDeviceComboType.Single;
      Devices = [(device, 1)];
      OptionsString = optionsString;
      SharedName = sharedName;
    }


    public NNEvaluatorDef(NNEvaluatorNetComboType netCombo,
                          IEnumerable<(NNEvaluatorNetDef, float, float, float, float, float, float)> nets,
                          NNEvaluatorDeviceComboType deviceCombo,
                          IEnumerable<(NNEvaluatorDeviceDef, float)> devices,
                          string optionsString,
                          string sharedName)
    {
      if (nets.Count() == 0 || devices.Count() == 0)
      {
        throw new Exception("Must have at least one net and one device");
      }

      Devices = devices.ToArray();
      DeviceCombo = deviceCombo;

      Nets = nets.ToArray();
      NetCombo = netCombo;
      OptionsString = optionsString;
      SharedName = sharedName;
    }


    #region Static factory methods

    /// <summary>
    /// Returns an NNEvaluatorDef corresponding to specified strings with network and device specifications.
    /// </summary>
    /// <param name="netSpecificationString"></param>
    /// <param name="deviceSpecificationString"></param>
    /// <param name="evaluatorOptions"></param>
    /// <returns></returns>
    public static NNEvaluatorDef FromSpecification(string netSpecificationString,
                                                   string deviceSpecificationString,
                                                   NNEvaluatorOptions evaluatorOptions = null)
    {
      return NNEvaluatorDefFactory.FromSpecification(netSpecificationString, deviceSpecificationString, evaluatorOptions);
    }


    /// <summary>
    /// Creates and returns an evaluator based on this definition.
    /// </summary>
    /// <returns></returns>
    public NNEvaluator ToEvaluator() => NNEvaluatorFactory.BuildEvaluator(this);


    #endregion

    #region Equality/equivalence testing 

    /// <summary>
    /// Returns if this evaluator generates identical network evaluations to another NNEvaluatorDef.
    /// </summary>
    /// <param name="otherDef"></param>
    /// <returns></returns>
    public bool NetEvaluationsIdentical(NNEvaluatorDef otherDef)
    {
      if (NetCombo != otherDef.NetCombo) return false;
      if (Nets.Length != otherDef.Nets.Length) return false;
      if (PositionTransform != otherDef.PositionTransform) return false;

      for (int i = 0; i < Nets.Length; i++)
      {
        if (Nets[i] != otherDef.Nets[i])
          return false;
      }
      return true;
    }

    /// <summary>
    /// Returns if the fractional allocations to the devices are uniform.
    /// </summary>
    public bool EqualFractions
    {
      get
      {
        bool equalFractions = true;
        for (int i = 1; i < Devices.Length; i++)
        {
          if (Devices[i].Fraction != Devices[0].Fraction)
            equalFractions = false;
        }
        return equalFractions;
      }
    }

    #endregion


    /// <summary>
    /// Modifies the evaluator definition to point to a specified network
    /// instead of the network currently specified.
    /// </summary>
    /// <param name="networkID"></param>
    public void TryModifyNetworkID(string networkID)
    {
      if (Nets.Length > 1)
      {
        throw new Exception("TryModifyNetworkID only supported with single nets");
      }

      Nets[0].Net = Nets[0].Net with { NetworkID = networkID };
    }


    /// <summary>
    /// Modifies the evaluator definition so that its devices point to the
    /// specified (absolute) device indices instead of those currently specified.
    ///
    /// Supports evaluators spanning one or multiple devices (such as a Split combo,
    /// e.g. "GPU:0,1"); the number of supplied IDs must match the number of devices.
    /// If the combo is Pooled nothing is done (the underlying evaluator is shared),
    /// nor if the evaluator runs on the processor with a certain number of threads.
    /// </summary>
    /// <param name="deviceIDs"></param>
    public void TrySetDeviceIndices(int[] deviceIDs)
    {
      if (DeviceCombo == NNEvaluatorDeviceComboType.Pooled || Devices[0].Device.DeviceIndexIsNumThreads)
      {
        // Nothing to do, we will be sharing the same evaluator (or the same threads of the processor)
        return;
      }

      if (deviceIDs.Length != Devices.Length)
      {
        throw new Exception($"Expected {Devices.Length} device IDs, was given {deviceIDs.Length}.");
      }

      for (int i = 0; i < Devices.Length; i++)
      {
        Devices[i].Device.DeviceIndex = deviceIDs[i];
      }
    }


    /// <summary>
    /// Modifies the evaluator definition so that it runs on the device(s) of a specified device slot
    /// (see NNDeviceSlots), as one of possibly several concurrent streams placed on that slot.
    ///
    /// The slot supplies WHERE the evaluator runs: the device indices, the (optional) remote
    /// host/port and the number of devices (which may differ from the number currently specified).
    /// The definition keeps WHAT is evaluated and how: the network(s), options and, unless the slot
    /// explicitly states one, the execution engine (e.g. TensorRTNative) and batch size hints
    /// of its first device.
    ///
    /// If the combo is Pooled nothing is done (the underlying evaluator is shared).
    /// </summary>
    /// <param name="slot">the device slot on which to run</param>
    /// <param name="streamIndex">index of the stream within the slot (distinguishes concurrent users of a remote slot)</param>
    public void TrySetDevices(NNDeviceSlot slot, int streamIndex = 0)
    {
      ArgumentNullException.ThrowIfNull(slot);

      if (DeviceCombo == NNEvaluatorDeviceComboType.Pooled)
      {
        // Nothing to do, we will be sharing the same evaluator
        return;
      }

      NNEvaluatorDeviceDef template = Devices[0].Device;
      if (template.DeviceIndexIsNumThreads)
      {
        // There is only one processor, and servers for other computers know only graphics cards.
        if (slot.Devices[0].RemoteHost != null)
        {
          throw new Exception($"An engine on the processor (CPU:{template.DeviceIndex}#{template.OverrideEngineType}) "
                            + $"cannot use a device slot on another computer ({slot.Devices[0].RemoteHost}).");
        }
        return;
      }

      int numDevices = slot.Devices.Length;

      (NNEvaluatorDeviceDef Device, float Fraction)[] newDevices = new (NNEvaluatorDeviceDef, float)[numDevices];
      for (int i = 0; i < numDevices; i++)
      {
        NNEvaluatorDeviceDef slotDevice = slot.Devices[i];
        newDevices[i] = (template with
        {
          DeviceIndex = slotDevice.DeviceIndex,
          RemoteHost = slotDevice.RemoteHost,
          RemotePort = slotDevice.RemotePort,
          GroupIndex = -1,
          StreamIndex = streamIndex,
          OverrideEngineType = slotDevice.OverrideEngineType ?? template.OverrideEngineType
        }, 1.0f / numDevices);
      }

      Devices = newDevices;
      DeviceCombo = numDevices == 1 ? NNEvaluatorDeviceComboType.Single : NNEvaluatorDeviceComboType.Split;
    }



    #region Cloning

    /// <summary>
    /// Returns a deep clone of the NNEvaluatorDef.
    ///
    /// This is necessary because an underlying NNEvaluatorDef may be replicated multiple times,
    /// each with a different target GPU ID.
    /// </summary>
    /// <returns></returns>
    public NNEvaluatorDef Clone()
    {
      NNEvaluatorDef ret = ObjUtils.DeepClone(this);
      ret.DynamicByPosPredicate = DynamicByPosPredicate;
      for (int i = 0; i < Devices.Length; i++)
      {
        ret.Devices[i].Device = Devices[i].Device with { };
      }

      return ret;
    }

    #endregion


    /// <summary>
    /// Returns string summary of evaluator definition.
    /// </summary>
    /// <returns></returns>
    public override string ToString()
    {
      string ret = $"<NNEvaluatorDef {NNNetSpecificationString.ToSpecificationString(NetCombo, Nets)} " +
                   $"{NNDevicesSpecificationString.ToSpecificationString(DeviceCombo, Devices)} ";

      if (PositionTransform != PositionTransformType.None)
      {
        ret += PositionTransform.ToString() + " ";
      }

      if (IsShared)
      {
        ret += "=" + SharedName;
      }

      return ret + ">";
    }

  }
}
