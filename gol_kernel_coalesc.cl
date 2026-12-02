__kernel void evolve(__global const uint * restrict univ,
                     __global uint       * restrict nw,
                     const int            w,
                     const int            h)
{
    int gid = (int)get_global_id(0);
    int total = w * h;
    if (gid >= total) return;

    int y = gid / w;
    int x = gid - y * w;

    int row_up  = ((y == 0)     ? (h - 1) : (y - 1)) * w;
    int row_mid = y * w;
    int row_dn  = ((y == h - 1) ? 0       : (y + 1)) * w;

    int xm = (x == 0)     ? (w - 1) : (x - 1);
    int xp = (x == w - 1) ? 0       : (x + 1);

    uint c = univ[row_mid + x];

    uint n = univ[row_up  + xm] + univ[row_up  + x] + univ[row_up  + xp]
           + univ[row_mid + xm]                     + univ[row_mid + xp]
           + univ[row_dn  + xm] + univ[row_dn  + x] + univ[row_dn  + xp];

    nw[gid] = (uint)(n == 3u || (n == 2u && c != 0u));
}

__kernel void copy_back(__global const uint * restrict nw,
                        __global uint       * restrict univ,
                        const int            w,
                        const int            h)
{
    int gid = (int)get_global_id(0);
    if (gid >= w * h) return;

    univ[gid] = nw[gid];
}