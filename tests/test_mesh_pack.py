"""Offline mesh timing and verification tests. Requires the blake3 package."""
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

from importlib.util import find_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from mesh_priority import rank
from verify_mesh_pack import graph, identity, unpack


def window(queue=0):
    a = b"draws: mesh 0000000000000001 + pixel 0000000000000002"
    b = b"draws: mesh 0000000000000003 + pixel 0000000000000004"
    prefix = f"GPU passes 1 {queue} 10 1000 800 ".encode()
    return [
        prefix + b"0 100 1 100 53:" + a + b"\n",
        prefix + b"1 300 1 300 53:" + b + b"0 1 0 1:x" * 798 + b"\n",
    ]


class TestPriority(unittest.TestCase):
    def test_expensive_first_preserves_leading_zeros(self):
        result = rank(window())
        self.assertEqual(result[0], ("0000000000000003", "0000000000000004", 30))
        self.assertEqual(result[1][2], 10)

    def test_incomplete_and_reordered_data(self):
        for lines in [window()[:1], window()[::-1], window(1), window() * 2]:
            with self.assertRaises(ValueError):
                rank(lines)


class TestPair(unittest.TestCase):
    @unittest.skipUnless(find_spec("blake3"), "install blake3 for the pair checksum test")
    def test_integrity_and_stage_order(self):
        from blake3 import blake3
        stage = b"DXBC" + bytes(20) + struct.pack("<II", 32, 0)
        other = stage[:4] + b"x" + stage[5:]
        key = identity((stage, other))
        data = key + struct.pack("<Q", len(stage)) + stage + other
        blob = data + blake3(data).digest()
        self.assertEqual(unpack(blob, key), (stage, other))
        for bad, wrong_key in [(blob, identity((other, stage))), (blob[:-1], key),
                               (blob[:60] + b"x" + blob[61:], key)]:
            with self.assertRaises(ValueError):
                unpack(bad, wrong_key)

    @staticmethod
    def mesh(value, reg=1, column=0):
        return f'''!0 = !{{void ()* @main, !"main", !1}}
!1 = !{{null, !2}}
!2 = !{{!3}}
!3 = !{{i32 0, !"T", i8 0, i8 0, !4}}
!4 = !{{i32 0}}
  %{reg} = add i32 1, {value}
  call void @dx.op.storeVertexOutput.i32(i32 171, i32 0, i32 0, i8 {column}, i32 %{reg})
  ret void'''

    def test_register_renaming_and_changed_math(self):
        before = {("T", 0): (3, 2, 1, 0, 1)}
        after = {("T", 0): (1, 1, 1, 0, 1)}

        def result(text, packed):
            with patch("subprocess.check_output", return_value=text):
                return graph("dxc", "sample", False, before, after, packed)

        expected = result(self.mesh(2, column=1), False)
        self.assertEqual(expected, result(self.mesh(2, reg=9), True))
        self.assertNotEqual(expected, result(self.mesh(3, reg=9), True))


if __name__ == "__main__":
    unittest.main()
