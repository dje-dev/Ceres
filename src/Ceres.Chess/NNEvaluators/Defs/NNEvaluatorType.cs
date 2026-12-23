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


#endregion

namespace Ceres.Chess.NNEvaluators.Defs
{
  public enum NNEvaluatorType
  {
    /// <summary>
    /// Leela Zero network (112 plane input format).
    /// </summary>
    LC0,

    /// <summary>
    /// Ceres neural network (TPG format).
    /// </summary>
    Ceres,

    /// <summary>
    /// In ONNX format to be run via ONNX runtime via CUDA execution provider
    /// </summary>
    ONNXViaORT,

    /// <summary>
    /// In ONNX format to be run via ONNX runtime with TensorRT execution provider
    /// </summary>
    ONNXViaTRT,

    /// <summary>
    /// TensorRT from ONNX format to be run via custom Ceres C++ DLL/library file
    /// </summary>
    TRT,

    /// <summary>
    /// Random policy and value, using a relatively wide policy distribution (leading to wide search trees)
    /// </summary>
    RandomWide,

    /// <summary>
    /// Random policy and value, using a relatively narrow policy distribution (leading to deep search trees)
    /// </summary>
    RandomNarrow,

    /// <summary>
    /// One evaluator used in early phase of search tree, second evalutor for remainder.
    /// </summary>
    ComboPhased,

    /// <summary>
    /// A custom evaluator installed into NNEvaluatorDefFactory.Custom1Factory.
    /// </summary>
    Custom1,

    /// <summary>
    /// A custom evaluator installed into NNEvaluatorDefFactory.Custom2Factory.
    /// </summary>
    Custom2,

    /// <summary>
    /// An Lc0 network compiled into an lc0ex neural executable (precompiled per-GPU kernels),
    /// with weights from the lc0ex builder's carrier .pb.gz (see NNEvaluatorLC0EX).
    /// </summary>
    LC0EX,

    /// <summary>
    /// A Fry chess transformer exported to ONNX (70-token input, 1968-move policy, expected-score value),
    /// run via ONNX Runtime with TensorRT or CUDA (see NNEvaluatorFry).
    /// </summary>
    Fry,

    /// <summary>
    /// Coherent but artificial policy and value, computed on the CPU without any network (see NNEvaluatorSynthetic).
    /// </summary>
    Synthetic
  };
}
