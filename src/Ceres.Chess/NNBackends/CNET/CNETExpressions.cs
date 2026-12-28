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

#endregion

namespace Ceres.Chess.NNBackends.CNET
{
  /// <summary>
  /// Computes the integer expressions in the plan of a .cnet file. They consist of numbers, variables, + - * / (rounded down),
  /// parentheses and the functions
  ///   up(a,b)                a / b rounded up
  ///   min(a,b), max(a,b)
  ///   eq(a,b)                1 if equal, otherwise 0
  ///   if(a,b,c)              b if a is not 0, otherwise c
  ///   pick(v1,c1,v2,c2,...)  the value with the lowest cost, the first one of equal ones
  /// </summary>
  internal sealed class CNETExpressions
  {
    readonly Dictionary<string, long> variables = new();

    string text;
    int position;


    /// <summary>
    /// Sets the value of a variable.
    /// </summary>
    public long this[string name]
    {
      set => variables[name] = value;
    }


    /// <summary>
    /// Returns the value of an expression with the present values of the variables.
    /// </summary>
    public long Evaluate(string expression)
    {
      (text, position) = (expression, 0);
      long value = Sum();
      return position == text.Length ? value : throw Error("unexpected character");
    }


    char Next => position < text.Length ? text[position] : '\0';

    bool Take(char c)
    {
      if (Next != c)
      {
        return false;
      }
      position++;
      return true;
    }

    Exception Error(string what) => new($"Invalid expression in a .cnet file, {what} at position {position}: {text}");


    long Sum()
    {
      long value = Product();
      while (true)
      {
        if (Take('+'))
        {
          value += Product();
        }
        else if (Take('-'))
        {
          value -= Product();
        }
        else
        {
          return value;
        }
      }
    }


    long Product()
    {
      long value = Factor();
      while (true)
      {
        if (Take('*'))
        {
          value *= Factor();
        }
        else if (Take('/'))
        {
          value /= Factor();
        }
        else
        {
          return value;
        }
      }
    }


    long Factor()
    {
      if (Take('('))
      {
        long value = Sum();
        return Take(')') ? value : throw Error("missing )");
      }

      int start = position;
      while (char.IsAsciiLetterOrDigit(Next))
      {
        position++;
      }
      string name = text[start..position];
      if (name.Length == 0)
      {
        throw Error("missing number or name");
      }
      if (char.IsAsciiDigit(name[0]))
      {
        return long.Parse(name);
      }
      if (!Take('('))
      {
        return variables.TryGetValue(name, out long value) ? value : throw Error($"unknown variable {name}");
      }

      List<long> a = new();
      do
      {
        a.Add(Sum());
      }
      while (Take(','));
      if (!Take(')'))
      {
        throw Error("missing )");
      }

      return (name, a.Count) switch
      {
        ("up", 2) => (a[0] + a[1] - 1) / a[1],
        ("min", 2) => Math.Min(a[0], a[1]),
        ("max", 2) => Math.Max(a[0], a[1]),
        ("eq", 2) => a[0] == a[1] ? 1 : 0,
        ("if", 3) => a[0] != 0 ? a[1] : a[2],
        ("pick", >= 2) when a.Count % 2 == 0 => a[Enumerable.Range(0, a.Count / 2).MinBy(i => a[2 * i + 1]) * 2],
        _ => throw Error($"unknown function {name} with {a.Count} arguments")
      };
    }
  }
}
