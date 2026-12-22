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
using System.Threading;

#endregion

namespace Ceres.Chess.NNEvaluators
{
  /// <summary>
  /// Gives the evaluators which share a device exclusive use of it, one batch at a time and in order of arrival.
  ///
  /// With an ordinary lock the device is idle from the end of one batch until the next evaluator's thread has
  /// woken up and started its own batch. Here a waiting evaluator hands over an action which launches its
  /// (already uploaded) batch, and the thread which leaves the gate runs that action immediately.
  /// The waiting thread may then take its time to wake up, because the device is already busy with its batch.
  /// </summary>
  public sealed class DeviceExecutionGate
  {
    private sealed class Waiter
    {
      internal Action Launch;
      internal Exception Error;
      internal readonly ManualResetEventSlim Entered = new(false);
    }

    private readonly Lock lockObj = new();
    private readonly Queue<Waiter> waiters = new();
    private bool inUse;


    /// <summary>
    /// Waits until the device is available to the caller and the specified action (if any) was run.
    /// The action must only start work on the device, and may be run by another thread.
    /// If it throws, the exception is rethrown here and the gate is not entered.
    /// </summary>
    public void Enter(Action launch)
    {
      Waiter waiter = null;
      lock (lockObj)
      {
        if (inUse)
        {
          waiter = new Waiter() { Launch = launch };
          waiters.Enqueue(waiter);
        }
        else
        {
          inUse = true;
        }
      }

      Exception error;
      if (waiter == null)
      {
        error = Run(launch);
      }
      else
      {
        waiter.Entered.Wait(); // (not disposed, because the other thread may still be inside Set)
        error = waiter.Error;
      }

      if (error != null)
      {
        Exit();
        throw new Exception("Launch of a batch failed: " + error.Message, error);
      }
    }


    /// <summary>
    /// Makes the device available to the next evaluator and launches its batch (if one is waiting).
    /// To be called as soon as the caller's work on the device is complete.
    /// </summary>
    public void Exit()
    {
      Waiter next;
      lock (lockObj)
      {
        if (!waiters.TryDequeue(out next))
        {
          inUse = false;
          return;
        }
      }

      next.Error = Run(next.Launch);
      next.Entered.Set();
    }


    private static Exception Run(Action launch)
    {
      try
      {
        launch?.Invoke();
        return null;
      }
      catch (Exception exc)
      {
        return exc;
      }
    }
  }
}
