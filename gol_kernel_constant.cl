__constant int DX[8] = { -1,  0,  1, -1, 1, -1, 0, 1 };
__constant int DY[8] = { -1, -1, -1,  0, 0,  1, 1, 1 };

__constant uint RULE[18] = {
    0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u
};

__kernel void evolve(__global const uint * restrict univ,
                     __global uint       * restrict nw,
                     const int            w,
                     const int            h)
{
    int gid = (int)get_global_id(0);
    if (gid >= w * h) return;

    int y = gid / w;
    int x = gid - y * w;
    uint n = 0u;

    for (int k = 0; k < 8; k++) {
        int ny = y + DY[k];
        ny = (ny < 0) ? (h - 1) : ((ny >= h) ? 0 : ny);

        int nx = x + DX[k];
        nx = (nx < 0) ? (w - 1) : ((nx >= w) ? 0 : nx);

        n += univ[ny * w + nx];
    }

    uint c = (univ[gid] != 0u) ? 1u : 0u;
    nw[gid] = RULE[c * 9u + n];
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