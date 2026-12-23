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
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

#endregion

#pragma warning disable SYSLIB5003 // SVE intrinsics are still flagged as experimental

namespace Ceres.MCGS.Utils;

/// <summary>
/// Provides methods for issuing processor prefetch instructions to improve cache performance.
/// </summary>
public static class Prefetcher
{
  public enum CacheLevel
  {
    None,
    Level0,
    Level1,
    Level2
  };

  /// <summary>
  /// If software prefetching is enabled. Can be switched off (for A/B timing) by setting the
  /// environment variable CERES_PREFETCH=0. As a static readonly field the value is a constant
  /// to the optimizing JIT, so the disabled branch costs nothing.
  /// </summary>
  static readonly bool Enabled = System.Environment.GetEnvironmentVariable("CERES_PREFETCH") != "0";

  /// <summary>
  /// Returns true if prefetch instructions are available (x86/x64 via SSE, ARM64 via SVE).
  /// </summary>
  public static bool IsPrefetchSupported
  {
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    get => Enabled && (Sse.IsSupported || Sve.IsSupported);
  }


  /// <summary>
  /// Issues a level 1 prefetch instruction for the specified address
  /// (no-op on platforms having neither SSE nor SVE).
  /// </summary>
  /// <param name="address"></param>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  public static unsafe void PrefetchLevel1(void* address)
  {
#if DEBUG
    unsafe
    {
      byte _ = *((byte*)address); // would trigger access violation if invalid
    }
#endif

    if (!Enabled)
    {
      return;
    }

    if (Sse.IsSupported)
    {
      // Unclear if prefetch to level 1 or level 2 is faster.
      Sse.Prefetch1(address);
    }
    else if (Sve.IsSupported)
    {
      // .NET exposes no scalar PRFM. The SVE contiguous prefetch of one vector starting at a
      // line-aligned address touches exactly one cache line for all common vector lengths.
      Sve.Prefetch8Bit(Sve.CreateTrueMaskByte(), address, SvePrefetchType.LoadL1Temporal);
    }
  }


  static readonly bool StoreIntentEnabled = System.Environment.GetEnvironmentVariable("CERES_PREFETCH_STORE") != "0";

  /// <summary>
  /// Issues a level 1 prefetch for an address which is about to be written, obtaining the cache line
  /// in writable state on ARM64 (x86 has no corresponding instruction exposed by .NET, so there
  /// this is identical to PrefetchLevel1).
  /// </summary>
  /// <param name="address"></param>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  public static unsafe void PrefetchLevel1ForWrite(void* address)
  {
    if (StoreIntentEnabled && Enabled && !Sse.IsSupported && Sve.IsSupported)
    {
      Sve.Prefetch8Bit(Sve.CreateTrueMaskByte(), address, SvePrefetchType.StoreL1Temporal);
    }
    else
    {
      PrefetchLevel1(address);
    }
  }


  /// <summary>
  /// Issues a processor prefetch instruction for the specified address and cache level
  /// (no-op on platforms having neither SSE nor SVE).
  /// </summary>
  /// <param name="address"></param>
  /// <param name="cacheLevel"></param>
  /// <exception cref="Exception"></exception>
  public static unsafe void PrefetchAt(void* address, CacheLevel cacheLevel)
  {
    if (!IsPrefetchSupported)
    {
      return;
    }

    switch (cacheLevel)
    {
      case CacheLevel.Level0:
        if (Sse.IsSupported)
        {
          Sse.Prefetch0(address);
        }
        else
        {
          Sve.Prefetch8Bit(Sve.CreateTrueMaskByte(), address, SvePrefetchType.LoadL1Temporal);
        }
        break;

      case CacheLevel.Level1:
        PrefetchLevel1(address);
        break;

      case CacheLevel.Level2:
        if (Sse.IsSupported)
        {
          Sse.Prefetch2(address);
        }
        else
        {
          Sve.Prefetch8Bit(Sve.CreateTrueMaskByte(), address, SvePrefetchType.LoadL3Temporal);
        }
        break;

      case CacheLevel.None:
        break;

      default:
        throw new Exception("Internal error: unsupported cache level");
    }
  }
}
