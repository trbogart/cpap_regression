"""Unit tests for cpap_regression. Run with: python -m unittest -v"""
import contextlib
import io
import math
import os
import tempfile
import unittest

import pandas as pd
import yaml

from cpap_regression import Field, Regression, default_config_file

BASE_FIELDS = [
    {'key': 'CAI', 'y_field': True},
    {'key': 'Pressure', 'x_field': True, 'discrete': True},
    {'key': 'AvgLR', 'filter_key': 'leak_rate', 'exclusion_code': 'L'},
    {'key': 'Usage', 'duration': True, 'exclusion_code': 'U'},
    {'key': 'PS', 'column': 'EPR', 'default': 0, 'exclusion_code': 'E'},
    {'key': 'PC', 'y_field': True, 'optional': True},
]


def make_rows(n: int = 6, **overrides) -> list[dict]:
    """Rows with valid data; overrides map column -> list of per-row values."""
    rows = []
    for i in range(n):
        rows.append({
            'Date': (pd.Timestamp('2026-01-01') + pd.Timedelta(days=i)).strftime('%m/%d/%Y'),
            'Pressure': 7.0 + 0.2 * i,
            'Excl': '',
            'CAI': 0.5 + i,
            'AvgLR': 1.0 + i,
            'Usage': f'{5 + i}:30',
            'EPR': '',
            'PC': 10 + i,
        })
    for column, values in overrides.items():
        for row, value in zip(rows, values):
            row[column] = value
    return rows


class RegressionTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def build(self, rows: list[dict] | None = None, filters: dict | None = None,
              fields: list[dict] | None = None, **config_overrides) -> Regression:
        """Write a CSV and config to a temp dir and construct a Regression (output captured in self.output)."""
        csv_path = os.path.join(self.tmp.name, 'data.csv')
        pd.DataFrame(rows if rows is not None else make_rows()).to_csv(csv_path, index=False)
        config = {
            'data_file': csv_path,
            'tag': None,
            'save_logs': False,
            'stats': {'enabled': False},
            'outliers': {'enabled': False, 'threshold': 3.5, 'min_data': 10, 'verbose': False},
            'next_pressure': {'enabled': False},
            'filter': filters or {},
            'fields': fields if fields is not None else BASE_FIELDS,
        }
        config.update(config_overrides)
        config_path = os.path.join(self.tmp.name, 'bilevel.yaml')
        with open(config_path, 'w') as file:
            yaml.safe_dump(config, file)

        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                return Regression(config_path)
        finally:
            self.output = out.getvalue()

    def assertBuildFails(self, message: str, **kwargs):
        with self.assertRaises(SystemExit):
            self.build(**kwargs)
        self.assertIn(message, self.output)

    def dates(self, regression: Regression) -> list[str]:
        return list(regression.df['Date'])


class TestField(unittest.TestCase):
    def test_defaults(self):
        field = Field.from_config({'key': 'AvgLR'})
        self.assertEqual(field.name, 'AvgLR')
        self.assertEqual(field.title, 'AvgLR')
        self.assertEqual(field.filter_key, 'avglr')
        self.assertIsNone(field.exclusion_code)
        self.assertFalse(field.duration)
        self.assertTrue(field.enabled)
        self.assertTrue(field.plot)
        self.assertFalse(field.active)  # not an x, y, or multi_x field

    def test_custom_values(self):
        field = Field.from_config({'key': 'AvgLR', 'name': 'Leak', 'filter_key': 'leak_rate',
                                   'exclusion_code': 'L', 'duration': True, 'y_field': True})
        self.assertEqual(field.title, 'Leak')
        self.assertEqual(field.filter_key, 'leak_rate')
        self.assertEqual(field.exclusion_code, 'L')
        self.assertTrue(field.duration)
        self.assertTrue(field.active)
        self.assertTrue(field.multi_y_field)

    def test_value_display_name(self):
        for value_config, expected in (({}, 'Dilator'), ({'name': 'Any'}, 'Any (ND)'), ({'key': 'Other'}, 'Other'),
                                       ({'display_name': 'Any Dilator'}, 'Any Dilator')):
            with self.subTest(value_config):
                field = Field.from_config({'key': 'ND', 'name': 'Nasal Dilator', 'display_name': 'Dilator',
                                           'encoded_values': [{'value': '*', 'key': 'ND', **value_config}]})
                self.assertEqual(field.value_fields[0][1].display_name, expected)

    def test_display_name(self):
        for config, expected in (({}, 'PS'), ({'column': 'EPR'}, 'EPR'), ({'name': 'Support'}, 'Support (PS)'),
                                 ({'column': 'EPR', 'name': 'Support'}, 'Support (EPR)'),
                                 ({'name': 'Support', 'display_name': None}, 'Support (PS)'),
                                 ({'name': 'Support', 'display_name': 'Pressure Support'}, 'Pressure Support')):
            with self.subTest(config=config):
                self.assertEqual(Field.from_config({'key': 'PS', **config}).display_name, expected)

    def test_impute(self):
        self.assertIsNone(Field.from_config({'key': 'Wt'}).impute)
        self.assertEqual(Field.from_config({'key': 'Wt', 'impute': 'last'}).impute, 'last')
        with self.assertRaises(ValueError):
            Field.from_config({'key': 'Wt', 'impute': 'mean'})

    def test_optional_with_default(self):
        for default in (0, 'A'):
            with self.subTest(default=default), self.assertRaisesRegex(ValueError, "'optional' and 'default'"):
                Field.from_config({'key': 'CC', 'optional': True, 'default': default})

    def test_invalid_exclusion_code(self):
        for code in ('LU', '', 1):
            with self.subTest(code=code), self.assertRaises(ValueError):
                Field.from_config({'key': 'AvgLR', 'exclusion_code': code})


class TestDurationToHours(unittest.TestCase):
    def test_converts_h_mm(self):
        hours = Regression._duration_to_hours(pd.Series(['7:30', '0:45', '10:00']))
        self.assertEqual(list(hours), [7.5, 0.75, 10.0])

    def test_invalid_becomes_nan(self):
        hours = Regression._duration_to_hours(pd.Series(['7:30', '--', None]))
        self.assertEqual(hours.iloc[0], 7.5)
        self.assertTrue(math.isnan(hours.iloc[1]))
        self.assertTrue(math.isnan(hours.iloc[2]))

    def test_numeric_unchanged(self):
        values = pd.Series([7.5, 6.0])
        self.assertIs(Regression._duration_to_hours(values), values)

    def test_mixed_fractional_hours_and_h_mm(self):
        hours = Regression._duration_to_hours(pd.Series(['7.5', '6:15', '8']))
        self.assertEqual(list(hours), [7.5, 6.25, 8.0])


class TestImputeLast(unittest.TestCase):
    def test_fills_with_last_known_value(self):
        values, count = Regression._impute_last(pd.Series([210.0, None, None, 208.5, None]))
        self.assertEqual(list(values), [210.0, 210.0, 210.0, 208.5, 208.5])
        self.assertEqual(count, 3)

    def test_leading_missing_not_filled(self):
        values, count = Regression._impute_last(pd.Series([None, 210.0, None]))
        self.assertTrue(math.isnan(values.iloc[0]))
        self.assertEqual(values.iloc[2], 210.0)
        self.assertEqual(count, 1)

    def test_invalid_values_not_filled_or_used(self):
        values, count = Regression._impute_last(pd.Series(['210', '--', None]))
        self.assertTrue(math.isnan(values.iloc[1]))  # invalid stays invalid (reported later)
        self.assertEqual(values.iloc[2], 210.0)  # last *valid* value
        self.assertEqual(count, 1)

    def test_duration(self):
        values, count = Regression._impute_last(pd.Series(['7:30', None, '6:00']), duration=True)
        self.assertEqual(list(values), [7.5, 7.5, 6.0])
        self.assertEqual(count, 1)


class TestValidPressure(unittest.TestCase):
    def make(self, size: float, offset: float = 0.0) -> Regression:
        regression = Regression.__new__(Regression)
        regression.pressure_size = size
        regression.pressure_offset = offset
        return regression

    def test_scalar(self):
        regression = self.make(0.2)
        self.assertEqual(regression._to_valid_pressure(7.27), 7.2)
        self.assertEqual(regression._to_valid_pressure(7.33), 7.4)
        self.assertIsInstance(regression._to_valid_pressure(7.33), float)

    def test_ties_round_up(self):
        regression = self.make(0.2)
        self.assertEqual(regression._to_valid_pressure(7.3), 7.4)  # 7.3 / 0.2 = 36.4999... in float
        self.assertEqual(regression._to_valid_pressure(7.1), 7.2)

    def test_offset(self):
        regression = self.make(0.5, offset=0.25)
        self.assertEqual(regression._to_valid_pressure(7.3), 7.25)
        self.assertEqual(regression._to_valid_pressure(7.6), 7.75)

    def test_series(self):
        regression = self.make(0.4)
        result = regression._to_valid_pressure(pd.Series([6.9, 7.0, 7.53, 8.01]))
        self.assertEqual(list(result), [6.8, 7.2, 7.6, 8.0])


class TestFilters(RegressionTestCase):
    def test_min_and_max_inclusive(self):
        regression = self.build(filters={'leak_rate': '2.0-4.0'})
        self.assertEqual(list(regression.df['AvgLR']), [2.0, 3.0, 4.0])

    def test_single_value(self):
        regression = self.build(filters={'leak_rate': 3.0})
        self.assertEqual(list(regression.df['AvgLR']), [3.0])

    def test_list_of_values(self):
        regression = self.build(filters={'leak_rate': [1.0, 4.0, 99.0]})
        self.assertEqual(list(regression.df['AvgLR']), [1.0, 4.0])

    def test_unset_filter_does_nothing(self):
        regression = self.build(filters={'leak_rate': None})
        self.assertEqual(len(regression.df), 6)
        self.assertEqual(regression.filters, [])

    def test_filters_true_pressure_before_bucketing(self):
        rows = make_rows(3, Pressure=[6.95, 7.05, 7.15])
        regression = self.build(rows=rows, filters={'pressure': '>=7.0'}, pressure_buckets={'size': 0.2})
        # 6.95 is dropped even though it would round to 7.0; remaining values are converted after filtering
        self.assertEqual(list(regression.df['Pressure']), [7.0, 7.2])

    def test_duration_filter(self):
        rows = make_rows(3, Usage=['5:59', '6:00', '8:15'])
        regression = self.build(rows=rows, filters={'usage': '>=6.0'})
        self.assertEqual(list(regression.df['Usage']), [6.0, 8.25])

    def test_include_all(self):
        rows = make_rows(4, Excl=['', 'L', 'L', ''])
        regression = self.build(rows=rows, filters={'leak_rate': '*'})
        self.assertEqual(len(regression.df), 4)  # nothing filtered, L exclusion code ignored
        self.assertIn("Dropped 0 rows for 'leak_rate' (*)", self.output)

    def test_include_all_from_yaml(self):
        # '*' must be quoted in YAML (a bare * is an alias)
        self.assertEqual(yaml.safe_load("leak_rate: '*'"), {'leak_rate': '*'})
        with self.assertRaises(yaml.YAMLError):
            yaml.safe_load('leak_rate: *')

    def test_filters_applied_in_config_order(self):
        regression = self.build(filters={'leak_rate': '<=4.0', 'usage': '>=7.0'})
        log = self.output
        self.assertLess(log.index("'leak_rate'"), log.index("'usage'"))
        self.assertEqual(len(regression.df), 2)

    def test_filter_only_field_is_loaded_and_converted(self):
        regression = self.build(filters={'usage': '>=0'})
        self.assertFalse(regression._is_field_enabled('Usage'))
        self.assertEqual(regression.df['Usage'].iloc[0], 5.5)


class TestFilterStrings(RegressionTestCase):
    def filtered(self, value, **kwargs) -> list[float]:
        return list(self.build(filters={'leak_rate': value}, **kwargs).df['AvgLR'])  # 1.0 through 6.0

    def test_values(self):
        for value, expected in [
            ('3', [3]), ('2-4', [2, 3, 4]), (' 2.0 - 4 ', [2, 3, 4]), ('3-3', [3]), (['1-2', 5], [1, 2, 5]),
            ('>4', [5, 6]), ('>=4', [4, 5, 6]), ('<3', [1, 2]), ('<= 3', [1, 2, 3]), (['<2', '>5'], [1, 6]),
            ('^3', [1, 2, 4, 5, 6]), (['^3', '^5'], [1, 2, 4, 6]), ('^2-5', [1, 6]), ('^>2', [1, 2]),
            (['2-5', '^3'], [2, 4, 5]), (['^3', '2-5'], [2, 4, 5]), (['>=2', '^>=4'], [2, 3]),
            ('*', [1, 2, 3, 4, 5, 6]), (['*', '^1'], [2, 3, 4, 5, 6]), (['<3', '>3'], [1, 2, 4, 5, 6]),
        ]:
            with self.subTest(value=value):
                self.assertEqual(self.filtered(value), expected)

    def test_negative_values(self):
        rows = make_rows(4, AvgLR=[-3, -2, -1, 0.5])
        for value, expected in [('-2', [-2]), ('-3--2', [-3, -2]), ('-1-.5', [-1, 0.5]), ('>-2', [-1, 0.5])]:
            with self.subTest(value=value):
                self.assertEqual(self.filtered(value, rows=rows), expected)

    def test_optional_field(self):
        rows = make_rows(4, PC=[10, '', 12, 14])
        for value, expected in [('>10', [3, 4]), ([None, '>12'], [2, 4]), ('^12', [1, 2, 4]), ([None, '^12'], [2])]:
            with self.subTest(value=value):
                regression = self.build(rows=rows, filters={'pc': value})
                self.assertEqual([int(date[-2:]) for date in self.dates(regression)], expected)

    def test_exclusion_ignores_exclusion_code(self):
        rows = make_rows(3, Excl=['', 'L', 'L'])
        self.assertEqual(self.filtered('^3', rows=rows), [1, 2])


class TestPressureFilterLimits(RegressionTestCase):
    def valid(self, value, pressures: tuple = (7.0, 7.4, 7.2)) -> list[float]:
        self.regression = self.build(rows=make_rows(len(pressures), Pressure=pressures), filters={'pressure': value},
                                     next_pressure={'enabled': True})
        self.assertEqual(self.regression.min_pressure, self.regression.valid_pressures[0])
        self.assertEqual(self.regression.max_pressure, self.regression.valid_pressures[-1])
        return self.regression.valid_pressures

    def test_valid_pressures(self):
        for value, expected in [
            (None, [7.0, 7.2, 7.4]), ('*', [7.0, 7.2, 7.4]), ('6.8-7.6', [6.8, 7.0, 7.2, 7.4, 7.6]),
            ('>=6.8', [6.8, 7.0, 7.2, 7.4]), ('>6.8', [7.0, 7.2, 7.4]), ('<7.8', [7.0, 7.2, 7.4, 7.6]),
            (['6.8-7.6', '^7.4'], [6.8, 7.0, 7.2, 7.6]), ([7.2, 7.6], [7.2, 7.6]),
        ]:
            with self.subTest(value=value):
                self.assertEqual(self.valid(value), expected)
                self.assertEqual(self.regression.last_pressure, 7.2)

    def test_last_pressure_not_included(self):
        for value, expected in [('^7.2', [7.0, 7.2, 7.4]), ('>7.2', [7.4]), ('<=7.0', [7.0])]:
            with self.subTest(value=value):
                self.assertEqual(self.valid(value), [p for p in expected if p != 7.2])
                self.assertIsNone(self.regression.last_pressure)
                self.assertIn("Last pressure (7.2) not included by 'pressure' filter", self.output)

    def test_converted_pressure_is_valid(self):
        # 7.05 is included, and converted to 7.0
        self.assertEqual(self.valid('>7.0', (7.05, 7.2)), [7.0, 7.2])


class TestNullFilters(RegressionTestCase):
    rows = make_rows(4, PC=[10, '', 12, '--'])

    def test_null_in_list_matches_missing(self):
        regression = self.build(rows=self.rows, filters={'pc': [None, 12]})
        self.assertEqual(self.dates(regression), ['2026-01-02', '2026-01-03', '2026-01-04'])

    def test_missing_not_matched_without_null(self):
        self.assertEqual(self.dates(self.build(rows=self.rows, filters={'pc': [12]})), ['2026-01-03'])
        self.assertEqual(self.dates(self.build(rows=self.rows, filters={'pc': 12})), ['2026-01-03'])

    def test_null_requires_optional_field(self):
        self.assertBuildFails("may only include null if field 'PS' is optional", filters={'ps': [None, 1]})


class TestEncodedFields(RegressionTestCase):
    fields = BASE_FIELDS + [{'key': 'ND', 'encoded': True, 'optional': True}, {'key': 'Mask', 'encoded': True}]
    rows = make_rows(5, ND=['IB', '', 'XB', ' ', 'IB '], Mask=['1', '2', '1', '02', '1'])

    def filtered_days(self, filters: dict, **kwargs) -> list[int]:
        regression = self.build(rows=kwargs.pop('rows', self.rows), fields=kwargs.pop('fields', self.fields),
                                filters=filters)
        return [int(date[-2:]) for date in self.dates(regression)]

    def test_filter_values(self):
        for value, expected in [('IB', [1, 5]), (['IB', 'XB'], [1, 3, 5]), ([None, 'IB'], [1, 2, 4, 5]),
                                ([None], [2, 4]), ('*', [1, 2, 3, 4, 5]), ('^IB', [2, 3, 4]),
                                (['^IB', '^XB'], [2, 4]), ([None, 'IB', '^IB'], [2, 4]), (None, [1, 2, 3, 4, 5])]:
            with self.subTest(value=value):
                self.assertEqual(self.filtered_days({'nd': value}), expected)

    def test_yaml_null(self):
        self.assertEqual(self.filtered_days(yaml.safe_load('nd: [~, IB]')), [1, 2, 4, 5])

    def test_numeric_codes_are_strings(self):
        self.assertEqual(self.filtered_days({'mask': 2}), [2])
        self.assertEqual(self.filtered_days({'mask': ['02', 1]}), [1, 3, 4, 5])

    def test_all_missing(self):
        rows = make_rows(3, ND=['', '', ''])
        self.assertEqual(self.filtered_days({'nd': [None, 'IB']}, rows=rows), [1, 2, 3])

    def test_missing_value_invalid_unless_optional(self):
        rows = make_rows(3, Mask=['A', '', 'B'])
        self.assertBuildFails("1 row (33.3%) for Mask:", rows=rows, fields=self.fields, filters={'mask': 'A'})

    def test_default_and_impute(self):
        rows = make_rows(4, Mask=['', 'A', '', 'B'])
        fields = BASE_FIELDS + [{'key': 'Mask', 'encoded': True, 'impute': 'last', 'default': 0}]
        self.assertEqual(self.filtered_days({'mask': 'A'}, rows=rows, fields=fields), [2, 3])
        self.assertEqual(self.filtered_days({'mask': 0}, rows=rows, fields=fields), [1])

    def test_invalid_filters(self):
        for value in (True, [False, 'IB']):
            with self.subTest(value=value):
                self.assertBuildFails('must be a string', rows=self.rows, fields=self.fields, filters={'nd': value})
        for value in ('>1', '^<=1', '^', ['IB', '^*']):
            with self.subTest(value=value):
                self.assertBuildFails("invalid value for encoded field 'ND'", rows=self.rows, fields=self.fields,
                                      filters={'nd': value})

    def test_only_supported_for_filtering(self):
        for option in ('y_field', 'x_field', 'multi_x_field', 'duration'):
            with self.subTest(option=option), self.assertRaises(ValueError):
                Field.from_config({'key': 'ND', 'encoded': True, option: True})


class TestValueFields(RegressionTestCase):
    rows = make_rows(5, ND=['IB', '', 'XB', '', 'IB'], Mask=['A', 'B', 'A', 'C*', 'B'])

    def build_field(self, key: str, filters: dict | None = None, rows: list[dict] | None = None,
                    **options) -> Regression:
        fields = BASE_FIELDS + [{'key': key, **options}]
        return self.build(rows=rows or self.rows, fields=fields, filters=filters)

    def x_keys(self, regression: Regression) -> list[str]:
        return [field.key for field in regression.x_fields if field.key != 'Pressure']

    def test_mapped_values_and_wildcard(self):
        regression = self.build_field('Mask', encoded_values=[{'value': 'A', 'key': 'Mask A1'}, {'value': 'B'},
                                                      {'value': '*', 'key': 'Unknown'}])
        self.assertEqual(self.x_keys(regression), ['Mask A1', 'Mask B', 'Unknown'])
        self.assertEqual(list(regression.df['Mask A1']), [1, 0, 1, 0, 0])
        self.assertEqual(list(regression.df['Mask B']), [0, 1, 0, 0, 1])
        self.assertEqual(list(regression.df['Unknown']), [0, 0, 0, 1, 0])
        self.assertNotIn('Mask', regression.df)
        self.assertEqual(regression.multi_x_fields, [])

    def test_base_key_reused_and_null_is_zero(self):
        regression = self.build_field('ND', name='Dilator', optional=True, encoded_values=[{'value': '*', 'key': 'ND'}])
        self.assertEqual(list(regression.df['ND']), [1, 0, 1, 0, 1])
        self.assertEqual(regression.x_fields[-1].name, 'Dilator')

    def test_filter_uses_base_value(self):
        regression = self.build_field('ND', optional=True, encoded_values=[{'value': '*', 'key': 'ND'}],
                                      filters={'nd': [None, 'IB']})
        self.assertEqual(list(regression.df['ND']), [1, 0, 0, 1])

    def test_null_value(self):
        regression = self.build_field('ND', optional=True, encoded_values=[{'value': None, 'key': 'None'},
                                                                           {'value': '*', 'key': 'Any'}])
        self.assertEqual(list(regression.df['None']), [0, 1, 0, 1, 0])
        self.assertEqual(list(regression.df['Any']), [1, 0, 1, 0, 1])

    def test_grouped_values(self):
        regression = self.build_field('Mask', encoded_values=[{'value': ['A', 'C*'], 'key': 'AC'}, {'value': 'B'}])
        self.assertEqual(list(regression.df['AC']), [1, 0, 1, 1, 0])

    def test_unknown_value(self):
        with self.assertRaises(SystemExit):
            self.build_field('Mask', encoded_values=[{'value': 'A'}, {'value': 'B'}])
        self.assertIn("Unknown value in 1 row (20.0%) for Mask (C*): 2026-01-04", self.output)

    def test_unknown_value_ignored_if_filtered(self):
        regression = self.build_field('Mask', encoded_values=[{'value': 'A'}, {'value': 'B'}],
                                      filters={'mask': ['A', 'B']})
        self.assertEqual(len(regression.df), 4)

    def test_create_fields_for_unknown_encoded_values(self):
        regression = self.build_field('Mask', name='M', create_fields_for_unknown_encoded_values=True)
        self.assertEqual(self.x_keys(regression), ['Mask A', 'Mask B', 'Mask C*'])
        self.assertEqual(regression.x_fields[-1].name, 'M C*')
        regression = self.build_field('Mask', create_fields_for_unknown_encoded_values=True,
                                      encoded_values=[{'value': 'A', 'key': 'First'}])
        self.assertEqual(self.x_keys(regression), ['First', 'Mask B', 'Mask C*'])

    def test_disabled_values(self):
        regression = self.build_field('Mask', encoded_values=[{'value': 'A', 'enabled': False},
                                                              {'value': 'B', 'x_field': False},
                                                      {'value': 'C*'}])
        self.assertEqual(self.x_keys(regression), ['Mask C*'])
        self.assertNotIn('Mask A', regression.df)

    def test_disabled_base_field(self):
        regression = self.build_field('Mask', enabled=False, encoded_values=[{'value': 'A'}])
        self.assertEqual(self.x_keys(regression), [])

    def test_constant_fields_skipped(self):
        regression = self.build_field('Mask', encoded_values=[{'value': 'A'}, {'value': 'D'},
                                                              {'value': '*', 'key': 'Other'}],
                                      filters={'mask': 'A'})
        self.assertEqual(self.x_keys(regression), [])
        self.assertIn("\nFields with only 1 value: Mask = A", self.output)

    def test_plot_inherited(self):
        regression = self.build_field('Mask', plot=True, encoded_values=[{'value': 'A'},
                                                                         {'value': '*', 'key': 'Other', 'plot': False}])
        self.assertEqual([field.plot for field in regression.x_fields[-2:]], [True, False])
        regression = self.build_field('Mask', plot=False, encoded_values=[{'value': 'A'}, {'value': 'B', 'plot': True},
                                                                          {'value': 'C*'}])
        self.assertEqual([field.plot for field in regression.x_fields[-3:]], [False, True, False])
        self.assertTrue(regression.x_fields[-1].discrete)

    def test_duplicate_fields(self):
        for values in ([{'value': 'A', 'key': 'X'}, {'value': 'B', 'key': 'X'}], [{'value': 'A', 'key': 'CAI'}],
                       [{'value': 'A', 'key': 'Date'}]):
            with self.subTest(values=values):
                with self.assertRaises(SystemExit):
                    self.build_field('Mask', encoded_values=values)
                self.assertIn('Duplicate field', self.output)

    def test_key_required(self):
        for value in (None, '*', ['A', 'B'], ['A']):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "'key' is required"):
                Field.from_config({'key': 'Mask', 'optional': True, 'encoded_values': [{'value': value}]})

    def test_null_value_with_default(self):
        with self.assertRaisesRegex(ValueError, 'may not include null if the field has a default'):
            Field.from_config({'key': 'Mask', 'default': 'A', 'encoded_values': [{'value': None, 'key': 'X'}]})

    def test_invalid_config(self):
        for options in ({'encoded_values': []}, {'encoded_values': None}, {'encoded_values': [{'key': 'X'}]},
                        {'encoded_values': ['A']},
                        {'encoded_values': [{'value': True}]}, {'encoded_values': [{'value': []}]},
                        {'encoded_values': [{'value': None, 'key': 'X'}]},
                        {'encoded_values': [{'value': 'A'}, {'value': ['B', 'A'], 'key': 'X'}]},
                        {'encoded_values': [{'value': 'A', 'y_field': True}]},
                        {'encoded_values': [{'value': '*', 'key': 'X'}],
                         'create_fields_for_unknown_encoded_values': True},
                        {'encoded_values': [{'value': 'A'}], 'x_field': True},
                        {'create_fields_for_unknown_encoded_values': True, 'multi_x_field': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Field.from_config({'key': 'Mask', **options})


class TestSingleValueFields(RegressionTestCase):
    def test_logged_once_and_disabled(self):
        rows = make_rows(3, AvgLR=[0.5] * 3, Usage=['7:30'] * 3, PC=[''] * 3, Mask=['A', 'B', 'A'])
        fields = BASE_FIELDS[:2] + [
            {'key': 'AvgLR', 'name': 'Leak', 'multi_x_field': True},
            {'key': 'Usage', 'duration': True},  # only used for filtering
            {'key': 'PC', 'y_field': True, 'optional': True},
            {'key': 'Mask', 'encoded_values': [{'value': 'A'}, {'value': 'B'}, {'value': 'C'}]},
        ]
        regression = self.build(rows=rows, fields=fields, filters={'avglr': '<=1', 'usage': '>=6'})
        self.assertIn('Fields with only 1 value: Leak (AvgLR) = 0.5, Mask C = 0, PC = missing, Usage = 7.5\n',
                      self.output)
        self.assertEqual(self.output.count('only 1 value'), 1)
        self.assertEqual([field.key for field in regression.enabled_fields], ['CAI', 'Pressure', 'Mask A', 'Mask B'])

    def test_checked_after_filtering(self):
        rows = make_rows(4, Mask=['A', 'B', 'A', 'B'])
        fields = BASE_FIELDS + [{'key': 'Mask', 'encoded': True}]
        self.build(rows=rows, fields=fields, filters={'mask': '*'})
        self.assertNotIn('only 1 value', self.output)
        self.build(rows=rows, fields=fields, filters={'mask': 'B'})
        self.assertLess(self.output.index("for 'mask' (B)"), self.output.index('Fields with only 1 value: Mask = B'))

    def test_unused_field_not_logged(self):
        self.build()  # PS only has 1 value, but isn't used
        self.assertNotIn('only 1 value', self.output)


class TestLogUnusedFields(RegressionTestCase):
    fields = BASE_FIELDS[:2] + [
        {'key': 'AvgLR', 'name': 'Leak'},
        {'key': 'Usage', 'duration': True},
        {'key': 'PS', 'column': 'EPR', 'x_field': True, 'enabled': False},
        {'key': 'Mask', 'encoded_values': [{'value': 'A'}, {'value': 'B', 'x_field': False},
                                           {'value': '*', 'key': 'Other', 'enabled': False}]},
        {'key': 'ND', 'enabled': False, 'encoded_values': [{'value': 'IB', 'enabled': False}]},
    ]
    rows = make_rows(3, Mask=['A', 'B', 'C'])

    def test_disabled_and_unused(self):
        self.build(rows=self.rows, fields=self.fields)
        self.assertIn('\n\nDisabled fields: EPR, ND, Other\nUnused fields: Leak (AvgLR), Mask B, Usage\n', self.output)

    def test_filter_field_is_used(self):
        self.build(rows=self.rows, fields=self.fields, filters={'usage': '>=1', 'avglr': None})
        self.assertIn('Unused fields: Leak (AvgLR), Mask B\n', self.output)

    def test_not_logged_if_none(self):
        self.build(fields=BASE_FIELDS[:2])
        self.assertNotIn('Disabled fields', self.output)
        self.assertNotIn('Unused fields', self.output)


class TestLogFields(RegressionTestCase):
    def log_fields(self, fields: list[dict]) -> list[str]:
        regression = self.build(fields=fields)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            regression._log_fields()
        return out.getvalue().strip().splitlines()

    def test_name_only_if_different(self):
        fields = [{'key': 'CAI', 'y_field': True}, {'key': 'PC', 'name': 'Pulse', 'y_field': True},
                  {'key': 'Pressure', 'x_field': True}, {'key': 'AvgLR', 'name': 'Leak', 'multi_x_field': True},
                  {'key': 'Usage', 'duration': True}]
        self.assertEqual(self.log_fields(fields), ['Y fields: CAI, Pulse (PC)', 'X fields: Pressure',
                                                   'Multi X fields: Leak (AvgLR)'])

    def test_no_fields(self):
        self.assertEqual(self.log_fields([{'key': 'CAI', 'y_field': True}])[1:],
                         ['X fields: None', 'Multi X fields: None'])


class TestDisabledFieldFilters(RegressionTestCase):
    @staticmethod
    def disable(key: str) -> list[dict]:
        return [{**field, 'enabled': False} if field['key'] == key else field for field in BASE_FIELDS]

    def test_filter_ignored(self):
        regression = self.build(fields=self.disable('AvgLR'), filters={'leak_rate': '<=2.0', 'usage': '>=6.0'})
        self.assertEqual(len(regression.df), 5)  # only usage applied
        self.assertNotIn('AvgLR', regression.df)
        self.assertIn("Ignored filter 'leak_rate' (<=2.0): field is disabled", self.output)

    def test_unset_filter_not_logged(self):
        self.build(fields=self.disable('AvgLR'), filters={'leak_rate': None})
        self.assertNotIn('Ignored filter', self.output)

    def test_column_not_required(self):
        rows = make_rows()
        for row in rows:
            del row['AvgLR']
        regression = self.build(rows=rows, fields=self.disable('AvgLR'), filters={'leak_rate': '<=2.0'})
        self.assertEqual(len(regression.df), 6)

    def test_exclusion_code_still_excludes(self):
        rows = make_rows(3, Excl=['', 'L', ''])
        regression = self.build(rows=rows, fields=self.disable('AvgLR'), filters={'leak_rate': '*'})
        self.assertEqual(len(regression.df), 2)

    def test_optional_and_invalid_values_ignored(self):
        self.build(fields=self.disable('PC'), filters={'pc': 'abc'})

    def test_pressure_filters_ignored(self):
        regression = self.build(fields=self.disable('Pressure'), filters={'pressure': '7.4-7.6'})
        self.assertEqual(len(regression.df), 6)
        self.assertEqual((regression.min_pressure, regression.max_pressure), (7.0, 8.0))

    def test_enabled_field_with_same_filter_key_used(self):
        fields = BASE_FIELDS + [{'key': 'Leak', 'filter_key': 'leak_rate', 'enabled': False}]
        regression = self.build(fields=fields, filters={'leak_rate': '<=2.0'})
        self.assertEqual(list(regression.df['AvgLR']), [1.0, 2.0])


class TestExclusionCodes(RegressionTestCase):
    rows = make_rows(5, Excl=['', 'L', 'U', 'D', 'LU'])

    def test_excluded_without_filter(self):
        regression = self.build(rows=self.rows)
        self.assertEqual(len(regression.df), 1)

    def test_filter_ignores_exclusion_code(self):
        regression = self.build(rows=self.rows, filters={'leak_rate': '<=100'})
        self.assertEqual(self.dates(regression), ['2026-01-01', '2026-01-02'])

    def test_multiple_filters_ignore_multiple_codes(self):
        regression = self.build(rows=self.rows, filters={'leak_rate': '<=100', 'usage': '>=0'})
        # D is never ignored
        self.assertEqual(self.dates(regression), ['2026-01-01', '2026-01-02', '2026-01-03', '2026-01-05'])

    def test_allow_apap(self):
        rows = make_rows(3, Excl=['', 'A', 'AL'])
        self.assertEqual(len(self.build(rows=rows).df), 1)
        self.assertEqual(len(self.build(rows=rows, filters={'allow_apap': True}).df), 2)
        self.assertEqual(len(self.build(rows=rows, filters={'allow_apap': True, 'leak_rate': '*'}).df), 3)

    def test_default_applied_to_filter_field(self):
        rows = make_rows(3, Excl=['', 'E', 'E'], EPR=['', 1, 2])
        regression = self.build(rows=rows, filters={'ps': [0, 2]})
        self.assertEqual(list(regression.df['PS']), [0, 2])


class TestFilterValidation(RegressionTestCase):
    def test_unknown_filter(self):
        self.assertBuildFails("Unknown filter 'leakrate'", filters={'leakrate': 1})

    def test_unknown_filter_even_if_unset(self):
        self.assertBuildFails("Unknown filter 'foo'", filters={'foo': None})

    def test_special_filters_are_not_fields(self):
        regression = self.build(filters={'max_days': None, 'min_date': None, 'max_date': None, 'allow_apap': None})
        self.assertEqual(regression.filters, [])

    def test_ambiguous_filter(self):
        fields = BASE_FIELDS + [{'key': 'Leak', 'filter_key': 'leak_rate'}]
        self.assertBuildFails("Ambiguous filter 'leak_rate'", fields=fields, filters={'leak_rate': '<=1'})

    def test_min_and_max_prefixes_not_supported(self):
        self.assertBuildFails("Unknown filter 'min_leak_rate'", filters={'min_leak_rate': 1})

    def test_invalid_values(self):
        for value in ([1, 'a'], 'abc', True, '', '^', '^*', '^^1', '>', '>abc', '=5', '6-5', '1-2-3', '5-', '6:30'):
            with self.subTest(value=value):
                self.assertBuildFails('must be a number, range', filters={'leak_rate': value})
        self.assertBuildFails('may not be an empty list', filters={'leak_rate': []})

    def test_limits_including_everything(self):
        for value in (['>=2', '<=4'], ['<4', '>2'], ['>=2', '<2']):
            with self.subTest(value=value):
                self.assertBuildFails('limits that include all values', filters={'leak_rate': value})

    def test_invalid_data_in_filter_field(self):
        rows = make_rows(3, AvgLR=[1.0, '--', 2.0])
        self.assertBuildFails("Invalid data in 1 row", rows=rows, filters={'leak_rate': '<=5'})

    def test_invalid_duration_in_filter_field(self):
        rows = make_rows(3, Usage=['7:00', '--', '8:00'])
        self.assertBuildFails("Invalid data in 1 row (33.3%) for Usage:", rows=rows, filters={'usage': '>=1'})

    def test_invalid_data_in_excluded_row_is_ignored(self):
        rows = make_rows(3, Excl=['', 'D', ''], AvgLR=[1.0, '--', 2.0], Usage=['7:00', '--', '8:00'])
        regression = self.build(rows=rows, filters={'leak_rate': '<=5', 'usage': '>=1'})
        self.assertEqual(len(regression.df), 2)


class TestMultiXRedundancy(RegressionTestCase):
    fields = [{'key': 'CAI', 'y_field': True}, {'key': 'PC', 'y_field': True, 'optional': True}] + [
        {'key': key, 'multi_x_field': True} for key in ('Pressure', 'EPAP', 'PS')]
    epaps = [5.0, 7.0, 6.0, 8.0, 5.0, 7.0, 5.0, 8.0]
    ps = [3.0, 3.2, 4.0, 3.4, 5.0, 4.4, 3.8, 4.8]

    def build_pressures(self, epaps: list[float] | None = None, fields: list[dict] | None = None,
                        max_r2: float | None = None, **columns) -> Regression:
        epaps = epaps or self.epaps
        pressures = [epap + ps for epap, ps in zip(epaps, self.ps)]
        rows = make_rows(8, Pressure=pressures, EPAP=epaps, PS=self.ps, **columns)
        return self.build(rows=rows, fields=fields or self.fields, multi_x_redundancy={'max_r2': max_r2})

    def x_keys(self, regression: Regression, y_key: str = 'CAI') -> list[str]:
        y_field = next(field for field in regression.y_fields if field.key == y_key)
        return list(regression._multi_xy(y_field)[0].columns)

    def test_third_pressure_field_dropped(self):
        pressures = [epap + ps for epap, ps in zip(self.epaps, self.ps)]
        for y, best in ((pressures, 'Pressure'), (self.epaps, 'EPAP'), ([-ps for ps in self.ps], 'PS')):
            for max_r2 in (None, 0.99, 1):
                with self.subTest(best=best, max_r2=max_r2):
                    keys = self.x_keys(self.build_pressures(CAI=y, max_r2=max_r2))
                    self.assertEqual(len(keys), 2)
                    self.assertIn(best, keys)

    def test_selected_for_each_y_field(self):
        pressures = [epap + ps for epap, ps in zip(self.epaps, self.ps)]
        regression = self.build_pressures(CAI=pressures, PC=self.epaps, max_r2=0.5)
        self.assertIn('Pressure', self.x_keys(regression, 'CAI'))
        self.assertIn('EPAP', self.x_keys(regression, 'PC'))
        self.assertNotIn('Pressure', self.x_keys(regression, 'PC'))
        self.assertEqual([field.key for field in regression.multi_x_fields], ['Pressure', 'EPAP', 'PS'])

    def date_fields(self) -> list[dict]:
        return self.fields[:1] + [{'key': key, 'multi_x_field': True} for key in ('Day', 'Wt')]

    def test_best_of_redundant_pair(self):
        weights = [210.0, 209.8, 209.9, 209.5, 209.4, 209.3, 209.0, 208.9]
        self.assertEqual(self.x_keys(self.build_pressures(fields=self.date_fields(), Wt=weights, CAI=weights)), ['Wt'])
        self.assertEqual(self.x_keys(self.build_pressures(fields=self.date_fields(), Wt=weights, CAI=range(8))), ['Day'])
        # not exactly redundant
        regression = self.build_pressures(fields=self.date_fields(), Wt=weights, CAI=weights, max_r2=1)
        self.assertEqual(self.x_keys(regression), ['Day', 'Wt'])

    def test_unrelated_fields_kept_regardless_of_fit(self):
        weights = [210.0, 208.0, 211.0, 209.0, 208.5, 210.5, 209.5, 210.0]
        regression = self.build_pressures(fields=self.date_fields(), Wt=weights, CAI=range(8))
        self.assertEqual(self.x_keys(regression), ['Day', 'Wt'])

    def test_tie_keeps_first(self):
        fields = self.fields[:1] + [{'key': key, 'multi_x_field': True} for key in ('Day', 'Wt')]
        weights = [210.0 - i for i in range(8)]  # exactly collinear with Day
        for x_fields, expected in ((fields, 'Day'), (fields[::-1], 'Wt')):
            with self.subTest(expected=expected):
                regression = self.build_pressures(fields=x_fields, Wt=weights, CAI=[1, 3, 2, 5, 4, 7, 6, 8])
                self.assertEqual(self.x_keys(regression), [expected])

    def test_constant_after_dropping_missing_y(self):
        # EPAP is constant when PC is available
        regression = self.build_pressures(epaps=[5.0, 5.0, 5.0, 5.0, 8.0, 9.0, 7.0, 6.0],
                                          fields=self.fields[:4], PC=[1, 3, 2, 5, '', '', '', ''], max_r2=1)
        self.assertEqual(self.x_keys(regression, 'PC'), ['Pressure'])
        self.assertEqual(self.x_keys(regression, 'CAI'), ['Pressure', 'EPAP'])

    def test_constant_y(self):
        regression = self.build_pressures(CAI=[1, 1, 1, 1, 1, 1, 1, 2], PC=[4, 4, 4, 4, 4, 4, 4, ''])
        self.assertEqual(len(self.x_keys(regression, 'CAI')), 2)

    def test_encoded_values_for_every_row(self):
        values = [{'value': value, 'multi_x_field': True} for value in ('A', 'B', 'C')]
        fields = self.fields[:1] + [{'key': 'Mask', 'encoded_values': values}]
        regression = self.build_pressures(fields=fields, CAI=[1, 5, 1, 5, 2, 1, 5, 3],
                                          Mask=['A', 'B', 'A', 'B', 'C', 'A', 'B', 'C'])
        keys = self.x_keys(regression)
        self.assertEqual(len(keys), 2)  # any 2 determine the third
        self.assertIn('Mask B', keys)

    def test_invalid_max_r2(self):
        for max_r2 in (-0.1, 0, 1.1):
            with self.subTest(max_r2=max_r2), self.assertRaises(SystemExit):
                self.build_pressures(max_r2=max_r2)

    def test_weights_match_fields(self):
        regression = self.build_pressures(CAI=self.epaps)
        x, _ = regression._multi_xy(regression.y_fields[0])
        x = x[['EPAP']]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            regression._print_multi_field_weights(regression.y_fields[0], x, [0.9])
        self.assertEqual(out.getvalue().splitlines(), ['- CAI (dropped Pressure, PS):', ' -- EPAP: 0.900'])


class TestColumns(RegressionTestCase):
    bilevel_fields = [
        {'key': 'CAI', 'y_field': True},
        {'key': 'Pressure', 'column': 'IPAP', 'x_field': True, 'discrete': True},
        {'key': 'PS', 'default': 0, 'exclusion_code': 'E', 'multi_x_field': True},
        {'key': 'EPAP', 'x_field': True},
    ]

    def bilevel_rows(self) -> list[dict]:
        rows = make_rows(3)
        for i, row in enumerate(rows):
            del row['EPR']
            row['IPAP'] = row.pop('Pressure') + 4
            row['PS'] = 3 + i
            row['EPAP'] = 6.5 + i
        return rows

    def test_column_and_name_defaults(self):
        self.assertEqual(Field.from_config({'key': 'PS'}).column, 'PS')
        field = Field.from_config({'key': 'PS', 'column': 'EPR'})
        self.assertEqual((field.column, field.name, field.filter_key), ('EPR', 'EPR', 'ps'))

    def test_bilevel_columns(self):
        regression = self.build(rows=self.bilevel_rows(), fields=self.bilevel_fields,
                                filters={'pressure': '>=11.1', 'ps': '*'})
        self.assertEqual(list(regression.df['Pressure']), [11.2, 11.4])
        self.assertEqual(list(regression.df['PS']), [4, 5])
        self.assertEqual(list(regression.df['EPAP']), [7.6, 8.6])  # nearest valid pressures
        self.assertEqual(regression.pressure_name, 'IPAP')

    def test_all_pressures_bucketed_after_filtering(self):
        rows = self.bilevel_rows()[:3]
        for row, ipap, epap, ps in zip(rows, (10.0, 11.3, 12.1), (6.4, 7.3, 7.7), (3.6, 4.0, 4.4)):
            row.update(IPAP=ipap, EPAP=epap, PS=ps)
        # 3.6 would be 4.0 if converted before filtering
        regression = self.build(rows=rows, fields=self.bilevel_fields, filters={'ps': '>=3.8'},
                                pressure_buckets={'size': 1, 'offset': 0.5})
        self.assertEqual(list(regression.df['Pressure']), [11.5, 12.5])
        self.assertEqual(list(regression.df['EPAP']), [7.5, 7.5])
        self.assertEqual(list(regression.df['PS']), [4.0, 4.0])  # offset not applied to PS

    def test_zero_and_missing_pressures_bucketed(self):
        fields = [{'key': 'CAI', 'y_field': True}, {'key': 'PS', 'column': 'EPR', 'default': 0, 'x_field': True},
                  {'key': 'EPAP', 'x_field': True, 'optional': True}]
        rows = make_rows(3, EPR=['', 1.1, 2], EPAP=[6.1, '', 7.0])
        regression = self.build(rows=rows, fields=fields, pressure_buckets={'offset': 0.1})
        self.assertEqual(list(regression.df['PS']), [0, 1.2, 2])
        self.assertEqual(list(regression.df['EPAP'].dropna()), [6.1, 7.1])

    def test_pressure_column_without_pressure_field(self):
        regression = self.build(fields=[{'key': 'CAI', 'y_field': True}])
        self.assertEqual(len(regression.df['Pressure']), 6)

    def test_duplicate_column(self):
        fields = self.bilevel_fields + [{'key': 'IPAP', 'x_field': True}]
        self.assertBuildFails("may not both use column 'IPAP'", rows=self.bilevel_rows(), fields=fields)


class TestImputeField(RegressionTestCase):
    fields = BASE_FIELDS + [{'key': 'Wt', 'multi_x_field': True, 'impute': 'last'}]

    def build_wt(self, wt: list, **kwargs) -> Regression:
        rows = kwargs.pop('rows', None) or make_rows(len(wt))
        for row, value in zip(rows, wt):
            row['Wt'] = value
        return self.build(rows=rows, fields=kwargs.pop('fields', self.fields), **kwargs)

    def test_missing_values_imputed(self):
        regression = self.build_wt([210.0, '', '', 208.0, ''])
        self.assertEqual(list(regression.df['Wt']), [210.0, 210.0, 210.0, 208.0, 208.0])
        self.assertIn("Imputed 3 rows missing Wt with last known value", self.output)

    def test_imputed_in_date_order(self):
        rows = make_rows(3)
        rows.reverse()  # CSV not in date order
        regression = self.build_wt([None, 208.0, 210.0], rows=rows)
        self.assertEqual(list(regression.df['Wt']), [210.0, 208.0, 208.0])

    def test_uses_value_from_excluded_row(self):
        rows = make_rows(3, Excl=['D', '', ''])
        regression = self.build_wt([210.0, '', 208.0], rows=rows)
        self.assertEqual(self.dates(regression), ['2026-01-02', '2026-01-03'])
        self.assertEqual(list(regression.df['Wt']), [210.0, 208.0])

    def test_uses_value_before_min_date(self):
        regression = self.build_wt([210.0, '', 208.0], filters={'min_date': '2026-01-02'})
        self.assertEqual(list(regression.df['Wt']), [210.0, 208.0])

    def test_leading_missing_is_invalid(self):
        with self.assertRaises(SystemExit):
            self.build_wt(['', 210.0, ''])
        self.assertIn("Invalid data in 1 row", self.output)
        self.assertIn('for Wt:', self.output)

    def test_leading_missing_uses_default(self):
        fields = BASE_FIELDS + [{'key': 'Wt', 'multi_x_field': True, 'impute': 'last', 'default': 200.0}]
        regression = self.build_wt(['', 210.0, ''], fields=fields)
        self.assertEqual(list(regression.df['Wt']), [200.0, 210.0, 210.0])

    def test_invalid_value_is_still_invalid(self):
        with self.assertRaises(SystemExit):
            self.build_wt([210.0, '--', ''])
        self.assertIn("Invalid data in 1 row", self.output)

    def test_not_imputed_when_field_not_loaded(self):
        fields = BASE_FIELDS + [{'key': 'Wt', 'multi_x_field': True, 'impute': 'last', 'enabled': False}]
        regression = self.build_wt([210.0, ''], fields=fields)
        self.assertNotIn('Wt', regression.df)


class TestBlankUsage(RegressionTestCase):
    def test_ignored_before_date_range(self):
        # blank first and last rows, including whitespace and otherwise invalid data
        rows = make_rows(5, Usage=['', '7:00', '7:30', '8:00', ' '], CAI=['', 1, 2, 3, ''])
        for filters in ({}, {'usage': '>=6'}):  # Usage field not loaded / loaded
            with self.subTest(filters=filters):
                regression = self.build(rows=rows, filters=filters)
                self.assertEqual(self.dates(regression), ['2026-01-02', '2026-01-03', '2026-01-04'])
                self.assertEqual(list(regression.df['Day']), [0, 1, 2])
                self.assertEqual(regression.num_days, 3)
                self.assertEqual('Usage' in regression.df, bool(filters))
                self.assertIn('Ignored 2 rows with blank Usage', self.output)
                self.assertIn('N=3 between 2026-01-02 and 2026-01-04 (3 days)', self.output)

    def test_max_days_counts_from_last_usage(self):
        rows = make_rows(5, Usage=['7:00', '7:00', '7:00', '', ''])
        regression = self.build(rows=rows, filters={'max_days': 2})
        self.assertEqual(self.dates(regression), ['2026-01-02', '2026-01-03'])

    def test_not_used_for_impute(self):
        fields = BASE_FIELDS + [{'key': 'Wt', 'multi_x_field': True, 'impute': 'last'}]
        rows = make_rows(3, Usage=['7:00', '', '7:00'], Wt=[210.0, 100.0, ''])
        self.assertEqual(list(self.build(rows=rows, fields=fields).df['Wt']), [210.0, 210.0])

    def test_without_usage_field(self):
        fields = [{'key': 'CAI', 'y_field': True}]
        regression = self.build(rows=make_rows(3, Usage=['7:00', '7:00', '']), fields=fields)
        self.assertEqual(len(regression.df), 2)

    def test_all_blank(self):
        with self.assertRaises(SystemExit):
            self.build(rows=make_rows(3, Usage=[''] * 3))


class TestRepoConfig(unittest.TestCase):
    def test_config_fields_and_filters_parse(self):
        for config_file in (default_config_file, 'bilevel.yaml'):
            with self.subTest(config_file=config_file):
                self.check_config(config_file)

    def check_config(self, config_file: str):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_file)
        with open(config_path) as file:
            config = yaml.safe_load(file)
        regression = Regression.__new__(Regression)
        regression.defer_logging = True
        regression.deferred_logs = []
        regression.all_fields = [Field.from_config(field_config) for field_config in config['fields']]
        with contextlib.redirect_stdout(io.StringIO()):
            filters = regression._parse_filters(config['filter'])
        set_keys = {key for key, value in config['filter'].items()
                    if value is not None and key not in Regression.special_filters}
        self.assertEqual({field_filter.field.filter_key for field_filter in filters}, set_keys)


if __name__ == '__main__':
    unittest.main()
