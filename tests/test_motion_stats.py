"""Exercise data-quality summaries using only artificial tables."""

import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from app.motion_stats import Counts, CsvError, read_csv


class MotionStatsTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / "样本 表格.CSV"
        self.cancelled = Event()

    def load(self, text, encoding="utf-8"):
        self.path.write_text(text, encoding=encoding, newline="")
        return read_csv(self.path, self.cancelled)

    def test_documented_example(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "运动分析 合成示例.csv"
        report = read_csv(path, self.cancelled)
        self.assertEqual(report.total, Counts(6, 2, [0, 0, 1, 1]))
        self.assertEqual(f"{report.total.completeness:.2%}", "91.67%")
        self.assertEqual(report.groups["配置"]["方案丙"], Counts(2, 0, [0, 0, 0, 0]))

    def test_bom_multiline_blank_cells_and_categories(self):
        report = self.load(
            " 配置名称 ,Profile_ID,字段,备注\r\n\r\n"
            '晴,101,  ,「正常」\r\n晴,102,"合成,\n样本",NA\r\n'
            "雨,101,null,n/a\r\n,101,NaN,完整\r\n",
            "utf-8-sig",
        )
        self.assertEqual(report.headers, ("配置名称", "Profile_ID", "字段", "备注"))
        self.assertEqual(report.total, Counts(4, 4, [1, 0, 3, 2]))
        self.assertEqual(report.total.missing_cells, 6)
        self.assertAlmostEqual(report.total.completeness, 10 / 16)
        self.assertEqual(report.groups["配置名称"]["晴"], Counts(2, 2, [0, 0, 1, 1]))
        self.assertEqual(report.groups["Profile_ID"]["101"], Counts(3, 3, [1, 0, 3, 1]))
        self.assertNotIn("", report.groups["配置名称"])
        self.assertNotIn("合成", repr(report))

    def test_gb18030_and_unknown_columns(self):
        report = self.load("时间,序号,长度\n早,1,1234\n晚,2,9876\n", "gb18030")
        self.assertEqual(report.total, Counts(2, 0, [0, 0, 0]))
        self.assertEqual(report.groups, {})
        self.assertNotIn("1234", repr(report))

    def test_supplied_game_csv_category_headers_only(self):
        for header in ("PUBG端游·常规模式·站姿无配件", "PUBG端游·战术竞技·站姿"):
            with self.subTest(header=header):
                report = self.load(f"{header},枪口,下挂,枪托,数值\nA,甲,乙,丙,\nA,甲,乙,丙,示例\n")
                self.assertEqual(report.total.rows, 2)
                self.assertEqual(report.groups[header]["A"].rows, 2)
                self.assertEqual(report.groups["枪口"]["甲"].rows, 2)
                self.assertNotIn("数值", report.groups)
                self.assertNotIn("示例", repr(report.groups))

    def test_unusable_labels_do_not_leak_or_yield_partial_counts(self):
        report = self.load('配置,group,内容\n甲,A,示例\n"1.2, 2.3",A,示例\n')
        self.assertEqual(list(report.groups), ["group"])
        self.assertEqual(report.total.rows, 2)
        self.assertNotIn("1.2", repr(report))

    def test_invalid_csv(self):
        for text in (
            "",
            " \n",
            "a,b\n",
            "1,2\n3,4",
            "a;b\n1;2",
            "a,A\n1,2",
            "a,Ａ\n1,2",
            "a, ,b\n1,2,3",
            'a,b\n"unfinished,1',
            "a,b\n1,2,3",
            "a,b\n1",
            "a,b\n1,\x00",
            "a,b\n1," + "v" * 300000,
        ):
            with self.subTest(text=text[:20]), self.assertRaises(CsvError):
                self.load(text)
        self.path.write_bytes(b"a,b\n\xff,\xff")
        with self.assertRaisesRegex(CsvError, "编码"):
            read_csv(self.path, self.cancelled)

    def test_unreadable_and_oversize_do_not_expose_path(self):
        for path in (
            self.path,
            self.path.with_suffix(".txt"),
            self.path.parent,
            Path("//invalid/test.csv"),
        ):
            with self.assertRaises(CsvError) as failure:
                read_csv(path, self.cancelled)
            self.assertNotIn(str(path), str(failure.exception))
        self.path.touch()
        with patch.object(Path, "stat", return_value=Mock(st_mode=0o100600, st_size=2**27)):
            with self.assertRaisesRegex(CsvError, "64 MiB"):
                read_csv(self.path, self.cancelled)

    def test_streaming_and_bounded_group_counts(self):
        with self.path.open("w", encoding="utf-8") as output:
            output.write("config_id,group,sample\n")
            for index in range(100_000):
                output.write(f"{index},A,generated\n")
        report = read_csv(self.path, self.cancelled)
        self.assertEqual(report.total.rows, 100_000)
        self.assertEqual(list(report.groups), ["group"])
        self.assertEqual(report.groups["group"]["A"], report.total)
        self.assertEqual(report.total.completeness, 1.0)

    def test_cancel_before_and_during_read(self):
        self.cancelled.set()
        with self.assertRaises(CancelledError):
            read_csv(self.path, self.cancelled)
        self.path.write_text("config,data\nA,1\nB,2\n", encoding="utf-8")
        event = Mock()
        event.is_set.side_effect = [False, False, False, True]
        with self.assertRaises(CancelledError):
            read_csv(self.path, event)
