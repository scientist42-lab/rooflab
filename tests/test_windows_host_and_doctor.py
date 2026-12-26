"""Unit tests for zero-dependency Windows host detection, doctor checks, and fit auto-profile."""

from __future__ import annotations

import ctypes
import struct
import unittest
from types import SimpleNamespace
from typing import Any

from rooflab import doctor as doctor_mod
from rooflab import roofline_probe as probe_mod
from rooflab import tier_b_probe as tier_b_mod
from rooflab import windows_host as win_mod


class _FakeKernel32:
    """In-memory mock of Win32 kernel32 memory, core-count, and ISA functions."""

    def __init__(
        self,
        *,
        total_phys_mib: int = 65536,
        avail_phys_mib: int = 49152,
        total_pagefile_mib: int = 81920,
        avail_pagefile_mib: int = 57344,
        physical_cores: int = 16,
        isa_ids: set[int] | None = None,
    ) -> None:
        self._total_phys = total_phys_mib * 1024 * 1024
        self._avail_phys = avail_phys_mib * 1024 * 1024
        self._total_pf = total_pagefile_mib * 1024 * 1024
        self._avail_pf = avail_pagefile_mib * 1024 * 1024
        self._cores = physical_cores
        self._isa_ids = isa_ids if isa_ids is not None else {40, 41}

    def GlobalMemoryStatusEx(self, ptr: Any) -> int:
        mem = ptr._obj
        mem.dwMemoryLoad = 25
        mem.ullTotalPhys = self._total_phys
        mem.ullAvailPhys = self._avail_phys
        mem.ullTotalPageFile = self._total_pf
        mem.ullAvailPageFile = self._avail_pf
        return 1

    def GetLogicalProcessorInformationEx(self, rel: Any, buf_ptr: Any, len_ptr: Any) -> int:
        rec_size = 48
        payload = bytearray()
        for _ in range(self._cores):
            payload.extend(struct.pack("<II", 0, rec_size))
            payload.extend(b"\x00" * (rec_size - 8))
        req = len(payload)
        if buf_ptr is None or int(len_ptr._obj.value) < req:
            len_ptr._obj.value = req
            return 0
        arr = buf_ptr._obj
        for idx, b in enumerate(payload):
            arr[idx] = b
        len_ptr._obj.value = req
        return 1

    def IsProcessorFeaturePresent(self, feat_id: Any) -> int:
        fid = int(getattr(feat_id, "value", feat_id))
        return 1 if fid in self._isa_ids else 0


class _FakeRegKey:
    def __init__(self, node: dict[str, Any]) -> None:
        self.node = node

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


class _FakeWinreg:
    HKEY_LOCAL_MACHINE = 0x80000002

    def __init__(self, tree: dict[str, dict[str, Any]]) -> None:
        self._tree = tree

    def OpenKey(self, root: Any, subkey: str) -> _FakeRegKey:
        if isinstance(root, _FakeRegKey):
            sub = root.node.get("_subkeys", {}).get(subkey)
            if sub is None:
                raise OSError(f"missing subkey {subkey}")
            return _FakeRegKey(sub)
        node = self._tree.get(subkey)
        if node is None:
            raise OSError(f"missing key {subkey}")
        return _FakeRegKey(node)

    def EnumKey(self, key: _FakeRegKey, idx: int) -> str:
        names = list(key.node.get("_subkeys", {}).keys())
        if idx < 0 or idx >= len(names):
            raise OSError("no more items")
        return names[idx]

    def QueryValueEx(self, key: _FakeRegKey, name: str) -> tuple[Any, int]:
        vals = key.node.get("_values", {})
        if name not in vals:
            raise OSError(f"missing value {name}")
        return vals[name], 1


class TestWindowsHostAndDoctor(unittest.TestCase):
    def test_windows_memory_cpu_isa_and_registry_adapters(self) -> None:
        k32 = _FakeKernel32(
            total_phys_mib=131072,
            avail_phys_mib=102400,
            total_pagefile_mib=147456,
            avail_pagefile_mib=118784,  # 28672 MiB committed <= 131072 MiB RAM -> 0 overflow
            physical_cores=16,
            isa_ids={40, 41},
        )
        wr = _FakeWinreg(
            {
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0": {
                    "_values": {"ProcessorNameString": "AMD Ryzen AI Max+ 395 w/ Radeon 8060S   "}
                },
                win_mod._DISPLAY_CLASS_SUBKEY: {
                    "_subkeys": {
                        "0000": {
                            "_values": {
                                "DriverDesc": "AMD Radeon(TM) 8060S Graphics",
                                "ProviderName": "Advanced Micro Devices, Inc.",
                                "MatchingDeviceId": r"PCI\VEN_1002&DEV_1586&SUBSYS_00001002",
                                "HardwareInformation.qwMemorySize": 512 * 1024 * 1024,
                            }
                        },
                        "0001": {
                            "_values": {
                                "DriverDesc": "Microsoft Basic Display Adapter",
                                "ProviderName": "Microsoft",
                                "MatchingDeviceId": "ROOT\\BASICDISPLAY",
                            }
                        },
                        "Properties": {"_values": {}},
                    }
                },
            }
        )

        def _fake_powercfg(cmd: list[str], **_kw: Any) -> SimpleNamespace:
            if cmd[0] == "powercfg":
                return SimpleNamespace(
                    returncode=0,
                    stdout=f"Power Scheme GUID: {win_mod._GUID_HIGH_PERFORMANCE}  (High performance)\n",
                )
            return SimpleNamespace(returncode=1, stdout="")

        win_info = win_mod.collect_windows_host_info(
            cmd_runner=_fake_powercfg,
            allow_live=False,
            kernel32=k32,
            winreg_mod=wr,
        )
        self.assertEqual(win_info["cpu_model"], "AMD Ryzen AI Max+ 395 w/ Radeon 8060S")
        self.assertEqual(win_info["physical_cores"], 16)
        self.assertEqual(win_info["cpu_isa"], ["AVX2", "AVX512F"])
        self.assertEqual(win_info["ram_total_mib"], 131072)
        self.assertEqual(win_info["ram_available_mib"], 102400)
        self.assertEqual(win_info["commit_used_mib"], 28672)
        self.assertEqual(win_info["swap_used_mib"], 0)
        self.assertEqual(win_info["power_plan"], "high_performance")
        self.assertEqual(len(win_info["display_adapters"]), 1)
        amd_gpu = win_info["display_adapters"][0]
        self.assertEqual(amd_gpu["vendor"], "AMD")
        self.assertEqual(amd_gpu["arch"], "gfx1151")
        self.assertTrue(amd_gpu["is_uma"])
        self.assertEqual(amd_gpu["vram_total_mib"], 512)
        self.assertEqual(amd_gpu["pci_device_id"], "0x1586")

        # Integration into detect_host_hardware + _profile_from_detected_host
        host = probe_mod.detect_host_hardware(
            system_name="Windows",
            which_fn=lambda _: None,
            windows_probe_fn=lambda: win_info,
        )
        self.assertEqual(host["cpu_model"], "AMD Ryzen AI Max+ 395 w/ Radeon 8060S")
        self.assertEqual(host["ram_total_mib"], 131072)
        self.assertEqual(host["swap_used_mib"], 0)
        self.assertEqual(len(host["gpus"]), 1)

        prof, canon = probe_mod._profile_from_detected_host(host)
        self.assertEqual(canon, "strix-halo-128g")
        self.assertEqual(prof.host_ram_mib, 131072)
        # Windows WDDM pool: 512 MiB BIOS VRAM + 50% of 131072 MiB RAM = 66048 MiB (not stuck at 512 MiB)
        self.assertEqual(prof.gpu_vram_mib, 512 + 65536)

    def test_windows_doctor_nvidia_and_commit_overflow_uses_windows_fixes(self) -> None:
        k32_overflow = _FakeKernel32(
            total_phys_mib=32768,
            avail_phys_mib=3072,
            total_pagefile_mib=65536,
            avail_pagefile_mib=28672,  # 36864 MiB committed -> 4096 MiB overflow
            physical_cores=8,
        )
        mem = win_mod.detect_windows_memory(kernel32=k32_overflow)
        self.assertEqual(mem["swap_used_mib"], 4096)

        win_host = {
            "system": "windows",
            "cpu_model": "Intel Core i9-14900K",
            "physical_cores": 24,
            "ram_total_mib": 32768,
            "ram_available_mib": 3072,
            "commit_limit_mib": 65536,
            "commit_used_mib": 36864,
            "swap_used_mib": 4096,
            "power_plan": "power_saver",
            "power_plan_name": "Power saver",
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA GeForce RTX 3090",
                    "cc_major": 8,
                    "cc_minor": 6,
                    "vram_total_mib": 24576,
                    "vram_used_mib": 300,
                    "pcie_gen": 4,
                    "pcie_gen_max": 4,
                    "pcie_width": 16,
                    "pcie_width_max": 16,
                    "pstate": 2,
                    "pstate_label": "P2",
                    "mem_clock_mhz": 9501.0,
                    "max_mem_clock_mhz": 9751.0,
                    "power_limit_w": 300.0,
                    "default_power_limit_w": 350.0,
                    "memory_temp_c": None,
                    "bar1_total_mib": 24576.0,
                    "rebar_enabled": True,
                }
            ],
        }
        rep = doctor_mod.run_doctor(host_info=win_host)
        cmap = {c["id"]: c for c in rep["checks"]}

        # Windows NVML guidance must use nvml.dll, never Linux libnvidia-ml.so.1
        self.assertIn("nvml.dll", cmap["nvidia_gpu0_p2_clamp"]["fix_cmd"])
        self.assertNotIn("libnvidia-ml.so.1", cmap["nvidia_gpu0_p2_clamp"]["fix_cmd"])
        self.assertIn("nvml.dll", cmap["nvidia_gpu0_power_limit"]["fix_cmd"])
        self.assertNotIn("libnvidia-ml.so.1", cmap["nvidia_gpu0_power_limit"]["fix_cmd"])
        self.assertIn("nvml.dll", cmap["nvidia_gpu0_memory_temp"]["detail"])

        # Windows host checks: commit overflow, powercfg power plan, no Linux swapoff or ulimit
        self.assertEqual(cmap["host_swap_used"]["status"], "FAIL")
        self.assertNotIn("swapoff", cmap["host_swap_used"]["fix_cmd"])
        self.assertIn("Task Manager", cmap["host_swap_used"]["fix_cmd"])
        self.assertEqual(cmap["windows_power_plan"]["status"], "WARN")
        self.assertIn("powercfg /setactive SCHEME_MIN", cmap["windows_power_plan"]["fix_cmd"])
        self.assertNotIn("ulimit_core", cmap)
        self.assertNotIn("cpu_scaling_governor", cmap)

        box = doctor_mod.render_doctor_ascii(rep)
        self.assertNotIn("sudo swapoff", box)
        self.assertNotIn("libnvidia-ml.so.1", box)

    def test_windows_doctor_amd_uma_uses_adrenalin_not_grub(self) -> None:
        win_amd_host = {
            "system": "windows",
            "cpu_model": "AMD Ryzen AI Max+ 395",
            "physical_cores": 16,
            "ram_total_mib": 131072,
            "ram_available_mib": 110000,
            "commit_limit_mib": 147456,
            "commit_used_mib": 20000,
            "swap_used_mib": 0,
            "power_plan": "balanced",
            "power_plan_name": "Balanced",
            "gpus": [
                {
                    "vendor": "AMD",
                    "name": "AMD Radeon(TM) 8060S Graphics",
                    "arch": "gfx1151",
                    "is_uma": True,
                    "vram_total_mib": 512,
                }
            ],
        }
        rep = doctor_mod.run_doctor(host_info=win_amd_host)
        cmap = {c["id"]: c for c in rep["checks"]}
        self.assertNotIn("amd_ttm_pages_limit", cmap)
        self.assertEqual(cmap["amd_windows_uma_allocation"]["status"], "WARN")
        self.assertIn("Adrenalin", cmap["amd_windows_uma_allocation"]["fix_cmd"])
        self.assertNotIn("GRUB_CMDLINE_LINUX", cmap["amd_windows_uma_allocation"]["fix_cmd"])
        self.assertEqual(cmap["host_swap_used"]["status"], "PASS")
        self.assertEqual(cmap["windows_power_plan"]["status"], "PASS")

    def test_powercfg_localized_guid_parsing_and_intel_profile_and_tier_b_windows(self) -> None:
        # German Windows powercfg output still resolves via canonical GUID
        de_out = f"GUID des Energieschemas: {win_mod._GUID_BALANCED}  (Ausbalanciert)\n"
        parsed = win_mod.parse_powercfg_output(de_out)
        self.assertEqual(parsed["normalized"], "balanced")
        self.assertEqual(parsed["name"], "Ausbalanciert")

        # Binary REG_BINARY MemorySize decoding (unsigned 32-bit + 64-bit QWORD)
        intel_ad = win_mod.parse_windows_display_adapter(
            {
                "DriverDesc": "Intel(R) Arc(TM) A770 Graphics",
                "ProviderName": "Intel Corporation",
                "MatchingDeviceId": r"PCI\VEN_8086&DEV_56A0",
                "HardwareInformation.qwMemorySize": struct.pack("<Q", 16 * 1024 * 1024 * 1024),
            }
        )
        self.assertIsNotNone(intel_ad)
        assert intel_ad is not None
        self.assertEqual(intel_ad["vendor"], "Intel")
        self.assertFalse(intel_ad["is_uma"])
        self.assertEqual(intel_ad["vram_total_mib"], 16384)

        prof, canon = probe_mod._profile_from_detected_host(
            {
                "system": "windows",
                "cpu_model": "Intel Core Ultra 9",
                "physical_cores": 16,
                "ram_total_mib": 65536,
                "gpus": [intel_ad],
            }
        )
        self.assertEqual(canon, "intel-arc")
        self.assertEqual(prof.gpu_arch, "intel_arc")
        self.assertEqual(prof.gpu_vram_mib, 16384)

        # Tier-B recommendations on Windows never suggest Linux swapoff
        recs = tier_b_mod._build_os_recommendations(
            {"ram_total_mib": 32768, "swap_used_mib": 1024, "gpus": []},
            "windows",
            (),
        )
        scopes = {r["scope"]: r for r in recs}
        self.assertIn("windows_pagefile_pressure", scopes)
        self.assertNotIn("swapoff", scopes["windows_pagefile_pressure"]["command"])

    def test_memorystatusex_struct_size_matches_win32_abi(self) -> None:
        # Win32 MEMORYSTATUSEX is 2 x uint32 (8 B) + 7 x uint64 (56 B) = 64 bytes exact.
        self.assertEqual(ctypes.sizeof(win_mod._MemoryStatusEx), 64)


if __name__ == "__main__":
    unittest.main()
