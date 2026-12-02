#define TILE_MAX_LOCAL 1024

__kernel void evolve(__global const uint * restrict univ,
                     __global uint       * restrict nw,
                     const int            w,
                     const int            h)
{
    __local uint tile[3][TILE_MAX_LOCAL + 2];

    int gid   = (int)get_global_id(0);
    int lid   = (int)get_local_id(0);
    int lsize = (int)get_local_size(0);
    int total = w * h;

    int y = 0, x = 0;
    int row_up = 0, row_mid = 0, row_dn = 0;

    if (gid < total) {
        y = gid / w;
        x = gid - y * w;
        row_up  = ((y == 0)     ? (h - 1) : (y - 1)) * w;
        row_mid = y * w;
        row_dn  = ((y == h - 1) ? 0       : (y + 1)) * w;

        tile[0][lid + 1] = univ[row_up  + x];
        tile[1][lid + 1] = univ[row_mid + x];
        tile[2][lid + 1] = univ[row_dn  + x];

        if (lid == 0) {
            int xm = (x == 0) ? (w - 1) : (x - 1);
            tile[0][0] = univ[row_up  + xm];
            tile[1][0] = univ[row_mid + xm];
            tile[2][0] = univ[row_dn  + xm];
        }
        if (lid == lsize - 1 || gid == total - 1) {
            int xp = (x == w - 1) ? 0 : (x + 1);
            tile[0][lid + 2] = univ[row_up  + xp];
            tile[1][lid + 2] = univ[row_mid + xp];
            tile[2][lid + 2] = univ[row_dn  + xp];
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    if (gid >= total) return;

    uint c = tile[1][lid + 1];
    uint n = tile[0][lid + 1] + tile[2][lid + 1];

    if (lid > 0 && x == 0) {
        int xm = w - 1;
        n += univ[row_up + xm] + univ[row_mid + xm] + univ[row_dn + xm];
    } else {
        n += tile[0][lid] + tile[1][lid] + tile[2][lid];
    }

    if (x == w - 1 && lid < lsize - 1 && gid < total - 1) {
        n += univ[row_up] + univ[row_mid] + univ[row_dn];
    } else {
        n += tile[0][lid + 2] + tile[1][lid + 2] + tile[2][lid + 2];
    }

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