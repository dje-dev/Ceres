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

#endregion

namespace Ceres.Chess.NNEvaluators
{
  /// <summary>
  /// Options relating to an NNEvaluator, including output head postprocessing.
  /// </summary>
  [Serializable]
  public record NNEvaluatorOptions
  {
    public const float DEFAULT_FRACTION_VALUE2 = 0f;
    public const float DEFAULT_VALUE1_TEMPERATURE = 1f;
    public const float DEFAULT_VALUE2_TEMPERATURE = 1f;
    public const float DEFAULT_POLICY_TEMPERATURE = 1f;
    public const float DEFAULT_POLICY1_TEMPERATURE = 1f;
    public const float DEFAULT_POLICY2_TEMPERATURE = 1f;
    public const float DEFAULT_ACTION_TEMPERATURE = 1f; 

    #region Value Head Options

    /// <summary>
    /// Constructor.
    /// </summary>
    public NNEvaluatorOptions()
    {
    }

    /// <summary>
    /// Fraction of the value head 2 that is used to blend into the primary value.
    /// </summary>
    public virtual float FractionValueHead2 { get; init; } = DEFAULT_FRACTION_VALUE2;

    /// <summary>
    /// Temperature for the value head 2. 
    /// </summary>
    public virtual float ValueHead1Temperature { get; init; } = DEFAULT_VALUE1_TEMPERATURE;

    /// <summary>
    /// Temperature for the value head 2.
    /// </summary>
    public virtual float ValueHead2Temperature { get; init; } = DEFAULT_VALUE2_TEMPERATURE;

    /// <summary>
    /// Optional scaling factor that determines the amount by which 
    /// the value 1 temperature is scaled based on position-specific value uncertainty.
    /// </summary>
    public virtual float Value1UncertaintyTemperatureScalingFactor { get; init; } = 0;

    /// <summary>
    /// Optional scaling factor that determines the amount by which 
    /// the value 2 temperature is scaled based on position-specific value uncertainty.
    /// </summary>
    public virtual float Value2UncertaintyTemperatureScalingFactor { get; init; } = 0;

    /// <summary>
    /// Number of additional PV children by which each evaluated position is extended.
    /// </summary>
    public int PVExtensionDepth { get; init; } = 0;

    /// <summary>
    /// If CUDA graphs are to be enabled (if supported by the backend).
    /// </summary>
    public bool EnableCUDAGraphs { get; init; } = true;

    /// <summary>
    /// Optimization level for the neural network evaluator.
    /// Valid values are 0 through 5 (inclusive), where 0 is no optimization and 5 is highest optimization.
    /// </summary>
    public virtual int OptimizationLevel { get; init; } = 3;

    #endregion

    #region Applying supplemental options

    /// <summary>
    /// Applies options from a dictionary to the given options object (or creates a new one if null).
    /// </summary>
    /// <param name="optionsDict"></param>
    /// <returns></returns>
    /// <exception cref="Exception"></exception>
    public virtual NNEvaluatorOptions OptionsWithOptionsDictApplied(Dictionary<string, string> optionsDict)
    {
      float pvExtensionDepth = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "DEPTH", PVExtensionDepth);

      float value1Temperature = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "V1TEMP", ValueHead1Temperature);
      float value2Temperature = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "V2TEMP", ValueHead2Temperature);
      float value2Weight = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "V2FRAC", FractionValueHead2);
      float policyUncertaintyScaling = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "POLUNC_SCALE", PolicyUncertaintyTemperatureScalingFactor);
      float policyTemperature = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "POLTEMP", PolicyTemperature);
      float policy2Weight = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "P2FRAC", FractionPolicyHead2);
      float policy1Temperature = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "P1TEMP", Policy1Temperature);
      float policy2Temperature = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "P2TEMP", Policy2Temperature);
      bool policy2BlendLogits = CheckOptionSpecifiedElseDefaultBoolean(optionsDict, "P2BLENDLOGITS", Policy2BlendLogits);
      float actionTemperature = CheckOptionSpecifiedElseDefaultFloat(optionsDict, "ACTTEMP", ActionTemperature);
      bool useCUDAGraphs = CheckOptionSpecifiedElseDefaultBoolean(optionsDict, "CUDAGRAPHS", EnableCUDAGraphs);
      int optimizationLevel = CheckOptionSpecifiedElseDefaultInt(optionsDict, "OPT", OptimizationLevel, 0, 5);

      if (value2Weight != 0 || value1Temperature != 1 || value2Temperature != 1)
      {
        Console.WriteLine("OVERRIDDEN V2FRAC/V1TEMP/V2TEMP: " + value2Weight + " " + value1Temperature + " " + value2Temperature);
      }

      NNEvaluatorOptions options = this with
      {
        FractionValueHead2 = value2Weight,
        ValueHead1Temperature = value1Temperature,
        ValueHead2Temperature = value2Temperature,
        PolicyTemperature = policyTemperature,
        FractionPolicyHead2 = policy2Weight,
        Policy1Temperature = policy1Temperature,
        Policy2Temperature = policy2Temperature,
        Policy2BlendLogits = policy2BlendLogits,
        ActionTemperature = actionTemperature,
        PVExtensionDepth = (int)pvExtensionDepth,
        EnableCUDAGraphs = useCUDAGraphs,
        PolicyUncertaintyTemperatureScalingFactor = policyUncertaintyScaling,
        OptimizationLevel = optimizationLevel,
      };

      return options;
    }

    #endregion

    #region Policy Head Options

    /// <summary>
    /// Base policy temperature to apply.
    /// </summary>
    public virtual float PolicyTemperature { get; init; } =  DEFAULT_POLICY_TEMPERATURE;

    /// <summary>
    /// Optional scaling factor that determines the amount by which
    /// the policy temperature is scaled based on position-specific policy uncertainty.
    /// </summary>
    public virtual float PolicyUncertaintyTemperatureScalingFactor { get; init; } = 0;

    /// <summary>
    /// Fraction of the policy head 2 that is used to blend into the primary policy.
    /// </summary>
    public virtual float FractionPolicyHead2 { get; init; } = 0f;

    /// <summary>
    /// Temperature applied to policy head 1 logits before blending with policy head 2.
    /// Value of 1.0 means no temperature adjustment.
    /// </summary>
    public virtual float Policy1Temperature { get; init; } = DEFAULT_POLICY1_TEMPERATURE;

    /// <summary>
    /// Temperature applied to policy head 2 logits before blending with policy head 1.
    /// Value of 1.0 means no temperature adjustment.
    /// </summary>
    public virtual float Policy2Temperature { get; init; } = DEFAULT_POLICY2_TEMPERATURE;

    /// <summary>
    /// If true, policy2 blending is performed by weighted addition in logit space (before softmax).
    /// If false, blending is performed after converting each head to probabilities.
    /// </summary>
    public virtual bool Policy2BlendLogits { get; init; } = true;

    /// <summary>
    /// Temperature applied to the action head (option ACTTEMP).
    /// If zero (the default) the evaluator chooses the temperature which brings the action head to the scale
    /// of the value used by the search (see ActionTemperatureCalibrator).
    /// </summary>
    public virtual float ActionTemperature { get; init; } = 0f;


    /// <summary>
    /// Returns true if any advanced policy features are requested that require
    /// a secondary policy head (Policy2 blending or per-head temperatures).
    /// </summary>
    public bool RequiresSecondaryPolicyHead =>
      FractionPolicyHead2 != 0
      || Policy1Temperature != DEFAULT_POLICY1_TEMPERATURE
      || Policy2Temperature != DEFAULT_POLICY2_TEMPERATURE;

    #endregion

    #region Head Overrides

    /// <summary>
    /// Optional list of head overrides.
    /// </summary>
    public NNEvaluatorHeadOverride[] HeadOverrides;


    #endregion

    #region Miscellaneous Options

    /// <summary>
    /// If true, monitor activations of the neural network. 
    /// </summary>
    public bool MonitorActivations { get; init; } = false;

    #endregion

    public bool UseMiddlegameSlowdown = false;

    #region Options helpers

    /// <summary>
    /// Returns value in dictinoary with specified key (parsed as a float) specified default if not found.
    /// </summary>
    /// <param name="options"></param>
    /// <param name="optionKey"></param>
    /// <param name="defaultValue"></param>
    /// <returns></returns>
    protected static float CheckOptionSpecifiedElseDefaultFloat(Dictionary<string, string> options,
                                                                string optionKey, float defaultValue)
    {
      float returnValue = defaultValue;
      string optionString = (options != null && options.Keys.Contains(optionKey))
                             ? options[optionKey]
                             : null;
      if (optionString != null)
      {
        if (!float.TryParse(optionString, out returnValue))
        {
          throw new Exception($"Invalid value for {optionKey}, expected number but got: {optionString}");
        }
      }

      return returnValue;
    }


    /// <summary>
    /// Returns value in dictionary with specified key (parsed as a "true" or "false") specified default if not found.
    /// </summary>
    /// <param name="options"></param>
    /// <param name="optionKey"></param>
    /// <param name="defaultValue"></param>
    /// <returns></returns>
    protected static bool CheckOptionSpecifiedElseDefaultBoolean(Dictionary<string, string> options,
                                                                 string optionKey, bool defaultValue)
    {
      bool returnValue = defaultValue;
      string optionString = (options != null && options.Keys.Contains(optionKey))
                             ? options[optionKey]
                             : null;
      if (optionString != null)
      {
        if (!bool.TryParse(optionString, out returnValue))
        {
          throw new Exception($"Invalid value for {optionKey}, expected 'true' or 'false' but got: {optionString}");
        }
      }

      return returnValue;
    }


    /// <summary>
    /// Returns value in dictionary with specified key (parsed as an int) or specified default if not found.
    /// Validates that the value is within the specified range.
    /// </summary>
    /// <param name="options"></param>
    /// <param name="optionKey"></param>
    /// <param name="defaultValue"></param>
    /// <param name="minValue"></param>
    /// <param name="maxValue"></param>
    /// <returns></returns>
    protected static int CheckOptionSpecifiedElseDefaultInt(Dictionary<string, string> options,
                                                            string optionKey, int defaultValue,
                                                            int minValue, int maxValue)
    {
      int returnValue = defaultValue;
      string optionString = (options != null && options.Keys.Contains(optionKey))
                             ? options[optionKey]
                             : null;
      if (optionString != null)
      {
        if (!int.TryParse(optionString, out returnValue))
        {
          throw new Exception($"Invalid value for {optionKey}, expected integer but got: {optionString}");
        }
        if (returnValue < minValue || returnValue > maxValue)
        {
          throw new Exception($"Invalid value for {optionKey}, expected value between {minValue} and {maxValue} but got: {returnValue}");
        }
      }

      return returnValue;
    }
    #endregion
  }
}
