// Compile with dxc -T cs_6_6 -Gis -O3 -Fo saturate.dxil -Fc saturate.asm saturate_probe.hlsl
// Compare IEEE bit patterns including both zero signs at the clamp output.
RWByteAddressBuffer results : register(u0);

uint mix_bits(uint x) {
  x = (x ^ (x >> 16)) * 0x7feb352d;
  x = (x ^ (x >> 15)) * 0x846ca68b;
  return x ^ (x >> 16);
}

static const uint edges[16] = {
    0, 0x80000000, 1, 0x80000001, 0x7fffff, 0x807fffff, 0x00800000, 0x80800000,
    0x7fc12345, 0xff800001, 0x7f800000, 0xff800000, 0x7f7fffff, 0x3f800000, 0xbf800000, 0x7f800001};

[numthreads(128, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
  // All edge pairs, then edge/random and random/random cases.
  uint u = i < 256 ? edges[i & 15] : ((i & 3) == 0 ? edges[(i >> 3) & 15] : mix_bits(i + 34567));
  uint v = i < 256 ? edges[(i >> 4) & 15] : ((i & 3) == 1 ? edges[(i >> 3) & 15] : mix_bits(i ^ 0x98abc123));
  float x = asfloat(u), y = asfloat(v);
  precise float p = x * y;
  precise float a = saturate((x == 0 || y == 0) ? 0.0 : p);
  precise float b = saturate(p);
  results.Store2(i * 8, uint2(asuint(a), asuint(b)));
}
