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

using System.Runtime.InteropServices;

#endregion

/// <summary>
/// Static interop for methods in Linux API.
/// Similar to: https://github.com/tmds/Tmds.LibC/tree/master/src/Sources/linux.common
/// </summary>
namespace Ceres.Base.OperatingSystem.Linux
{
  public unsafe static class LinuxAPI
  {
    // Note: for Mac OSX constants, see:
    // https://github.com/nneonneo/osx-10.9-opensource/blob/master/xnu-2422.1.72/bsd/sys/mman.h

    public const string LIBC = "libc.so.6"; // TODO: libSystem.dylib on macOS

    public const int PROT_NONE = 0;
    public const int PROT_READ = 1;
    public const int PROT_WRITE = 2;

    public const int MAP_SHARED = 1;
    public const int MAP_PRIVATE = 2;
    public const int MAP_SHARED_VALIDATE = 3;
    public const int MAP_TYPE = 0;
    public const int MAP_FIXED = 0x10;
    public static int MAP_ANONYMOUS => SoftwareManager.IsMacOSX ? 0x1000 : 0x20;
    public static int MAP_NORESERVE => SoftwareManager.IsMacOSX ? 0x0040 : 0x4000;
    public const int MAP_HUGETLB = 0x40000;
    public const int MAP_FILE = 0;

    /// <summary>
    /// madvise advice requesting transparent huge pages for a range (Linux, since 2.6.38).
    /// Unlike MAP_HUGETLB this needs no pre-reserved hugetlbfs pool and no privileges; it is a
    /// hint the kernel honors when THP is set to "madvise" or "always" (the common defaults).
    /// </summary>
    public const int MADV_HUGEPAGE = 14;

    /// <summary>
    /// madvise advice releasing the pages of a (private anonymous) range back to the kernel:
    /// they stop counting as resident immediately and read as zeros if touched again.
    /// </summary>
    public const int MADV_DONTNEED = 4;

    public const int MREMAP_MAYMOVE = 1;
    public const int MREMAP_FIXED = 2;

    public const int MFD_HUGETLB = 4;


    #region System configuration

    [DllImport(LIBC)] public static extern long sysconf(int name);


    /// <summary>
    /// Returns total amount of physical memory available.
    /// </summary>
    public static long PhysicalMemorySize
    {
      get
      {
        const int _SC_PAGESIZE = 30;
        const int _SC_PHYS_PAGES = 85;
        return sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE);
      }
    }

    #endregion

    //#define _SC_NPROCESSORS_CONF              9
    //#define _SC_NPROCESSORS_ONLN             10

    [DllImport(LIBC)] public static extern int getpid();

    #region Memory allocation 

    [DllImport(LIBC)] public static extern int munmap(void* addr, long length);

    [DllImport(LIBC)] public static extern int mprotect(void* addr, long len, int prot);

    [DllImport(LIBC)] public static extern int msync(void* addr, long len, int flags);

    [DllImport(LIBC)] public static extern int mlock(void* addr, long len);

    [DllImport(LIBC)] public static extern int mlock2(void* addr, long len, int flags);

    [DllImport(LIBC)] public static extern int munlock(void* addr, long len);

    [DllImport(LIBC)] public static extern int mlockall(int flags);

    [DllImport(LIBC)] public static extern int munlockall();

    [DllImport(LIBC)] public static extern void* mremap(void* old_address, long old_size, long new_size, int flags, void* new_address);

    [DllImport(LIBC)] public static extern void* mmap(void* addr, long len, int prot, int flags, int fildes, long off);

    [DllImport(LIBC)] public static extern int remap_file_pages(void* addr, long size, int prot, long pgoff, int flags);
    [DllImport(LIBC)] public static extern int memfd_create(byte* name, uint flags);
    [DllImport(LIBC)] public static extern int madvise(void* addr, long length, int advice);
    [DllImport(LIBC)] public static extern int mincore(void* addr, long length, byte* vec);

    #endregion

  }

}

