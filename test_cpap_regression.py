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

    def test_impute(self):
        self.assertIsNone(Field.from_config({'key': 'Wt'}).impute)
        self.assertEqual(Field.from_config({'key': 'Wt', 'impute': 'last'}).impute, 'last')
        with self.assertRaises(ValueError):
            Field.from_config({'key': 'Wt', 'impute': 'mean'})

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
        regression = self.build(filters={'min_leak_rate': 2.0, 'max_leak_rate': 4.0})
        self.assertEqual(list(regression.df['AvgLR']), [2.0, 3.0, 4.0])

    def test_single_value(self):
        regression = self.build(filters={'leak_rate': 3.0})
        self.assertEqual(list(regression.df['AvgLR']), [3.0])

    def test_list_of_values(self):
        regression = self.build(filters={'leak_rate': [1.0, 4.0, 99.0]})
        self.assertEqual(list(regression.df['AvgLR']), [1.0, 4.0])

    def test_unset_filter_does_nothing(self):
        regression = self.build(filters={'min_leak_rate': None})
        self.assertEqual(len(regression.df), 6)
        self.assertEqual(regression.filters, [])

    def test_filters_true_pressure_before_bucketing(self):
        rows = make_rows(3, Pressure=[6.95, 7.05, 7.15])
        regression = self.build(rows=rows, filters={'min_pressure': 7.0}, pressure_buckets={'size': 0.2})
        # 6.95 is dropped even though it would round to 7.0; remaining values are converted after filtering
        self.assertEqual(list(regression.df['Pressure']), [7.0, 7.2])

    def test_duration_filter(self):
        rows = make_rows(3, Usage=['5:59', '6:00', '8:15'])
        regression = self.build(rows=rows, filters={'min_usage': 6.0})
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
        regression = self.build(filters={'max_leak_rate': 4.0, 'min_usage': 7.0})
        log = self.output
        self.assertLess(log.index("'max_leak_rate'"), log.index("'min_usage'"))
        self.assertEqual(len(regression.df), 2)

    def test_filter_only_field_is_loaded_and_converted(self):
        regression = self.build(filters={'min_usage': 0})
        self.assertFalse(regression._is_field_enabled('Usage'))
        self.assertEqual(regression.df['Usage'].iloc[0], 5.5)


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
                                ([None], [2, 4]), ('*', [1, 2, 3, 4, 5]), (None, [1, 2, 3, 4, 5])]:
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
        self.assertBuildFails("in column 'Mask'", rows=rows, fields=self.fields, filters={'mask': 'A'})

    def test_default_and_impute(self):
        rows = make_rows(4, Mask=['', 'A', '', 'B'])
        fields = BASE_FIELDS + [{'key': 'Mask', 'encoded': True, 'impute': 'last', 'default': 0}]
        self.assertEqual(self.filtered_days({'mask': 'A'}, rows=rows, fields=fields), [2, 3])
        self.assertEqual(self.filtered_days({'mask': 0}, rows=rows, fields=fields), [1])

    def test_invalid_filters(self):
        for value in ([], ['*'], True, [False, 'IB']):
            with self.subTest(value=value):
                self.assertBuildFails('must be a string', rows=self.rows, fields=self.fields, filters={'nd': value})
        self.assertBuildFails("may not use encoded field 'ND'", rows=self.rows, fields=self.fields,
                              filters={'min_nd': 1})

    def test_only_supported_for_filtering(self):
        for option in ('y_field', 'x_field', 'multi_x_field', 'duration'):
            with self.subTest(option=option), self.assertRaises(ValueError):
                Field.from_config({'key': 'ND', 'encoded': True, option: True})


class TestDisabledFieldFilters(RegressionTestCase):
    @staticmethod
    def disable(key: str) -> list[dict]:
        return [{**field, 'enabled': False} if field['key'] == key else field for field in BASE_FIELDS]

    def test_filter_ignored(self):
        regression = self.build(fields=self.disable('AvgLR'), filters={'max_leak_rate': 2.0, 'min_usage': 6.0})
        self.assertEqual(len(regression.df), 5)  # only min_usage applied
        self.assertNotIn('AvgLR', regression.df)
        self.assertIn("Ignored filter 'max_leak_rate' (2.0): field is disabled", self.output)

    def test_unset_filter_not_logged(self):
        self.build(fields=self.disable('AvgLR'), filters={'max_leak_rate': None})
        self.assertNotIn('Ignored filter', self.output)

    def test_column_not_required(self):
        rows = make_rows()
        for row in rows:
            del row['AvgLR']
        regression = self.build(rows=rows, fields=self.disable('AvgLR'), filters={'max_leak_rate': 2.0})
        self.assertEqual(len(regression.df), 6)

    def test_exclusion_code_still_excludes(self):
        rows = make_rows(3, Excl=['', 'L', ''])
        regression = self.build(rows=rows, fields=self.disable('AvgLR'), filters={'leak_rate': '*'})
        self.assertEqual(len(regression.df), 2)

    def test_optional_and_invalid_values_ignored(self):
        self.build(fields=self.disable('PC'), filters={'min_pc': 'abc'})

    def test_pressure_filters_ignored(self):
        regression = self.build(fields=self.disable('Pressure'), filters={'min_pressure': 7.4, 'max_pressure': 7.6})
        self.assertEqual(len(regression.df), 6)
        self.assertEqual((regression.min_pressure, regression.max_pressure), (7.0, 8.0))

    def test_enabled_field_with_same_filter_key_used(self):
        fields = BASE_FIELDS + [{'key': 'Leak', 'filter_key': 'leak_rate', 'enabled': False}]
        regression = self.build(fields=fields, filters={'max_leak_rate': 2.0})
        self.assertEqual(list(regression.df['AvgLR']), [1.0, 2.0])


class TestExclusionCodes(RegressionTestCase):
    rows = make_rows(5, Excl=['', 'L', 'U', 'D', 'LU'])

    def test_excluded_without_filter(self):
        regression = self.build(rows=self.rows)
        self.assertEqual(len(regression.df), 1)

    def test_filter_ignores_exclusion_code(self):
        regression = self.build(rows=self.rows, filters={'max_leak_rate': 100})
        self.assertEqual(self.dates(regression), ['2026-01-01', '2026-01-02'])

    def test_multiple_filters_ignore_multiple_codes(self):
        regression = self.build(rows=self.rows, filters={'max_leak_rate': 100, 'min_usage': 0})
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
        self.assertBuildFails("Unknown filter 'max_leakrate'", filters={'max_leakrate': 1})

    def test_unknown_filter_even_if_unset(self):
        self.assertBuildFails("Unknown filter 'min_foo'", filters={'min_foo': None})

    def test_special_filters_are_not_fields(self):
        regression = self.build(filters={'max_days': None, 'min_date': None, 'max_date': None, 'allow_apap': None})
        self.assertEqual(regression.filters, [])

    def test_ambiguous_filter(self):
        fields = BASE_FIELDS + [{'key': 'Leak', 'filter_key': 'leak_rate'}]
        self.assertBuildFails("Ambiguous filter 'max_leak_rate'", fields=fields, filters={'max_leak_rate': 1})

    def test_optional_field(self):
        self.assertBuildFails("may not use optional field 'PC'", filters={'min_pc': 1})

    def test_non_numeric_min(self):
        self.assertBuildFails("must be a number", filters={'min_leak_rate': 'abc'})

    def test_include_all_only_for_values(self):
        self.assertBuildFails("must be a number", filters={'min_leak_rate': '*'})

    def test_invalid_values(self):
        for value in ([], ['*'], [1, 'a'], 'abc', True):
            with self.subTest(value=value):
                self.assertBuildFails('must be a number, a list of numbers', filters={'leak_rate': value})

    def test_invalid_data_in_filter_field(self):
        rows = make_rows(3, AvgLR=[1.0, '--', 2.0])
        self.assertBuildFails("Invalid data in 1 row", rows=rows, filters={'max_leak_rate': 5})

    def test_invalid_duration_in_filter_field(self):
        rows = make_rows(3, Usage=['7:00', '--', '8:00'])
        self.assertBuildFails("in column 'Usage'", rows=rows, filters={'min_usage': 1})

    def test_invalid_data_in_excluded_row_is_ignored(self):
        rows = make_rows(3, Excl=['', 'D', ''], AvgLR=[1.0, '--', 2.0], Usage=['7:00', '--', '8:00'])
        regression = self.build(rows=rows, filters={'max_leak_rate': 5, 'min_usage': 1})
        self.assertEqual(len(regression.df), 2)


class TestEpap(RegressionTestCase):
    fields = BASE_FIELDS[:4] + [
        {'key': 'PS', 'column': 'EPR', 'default': 0, 'exclusion_code': 'E', 'multi_x_field': True},
        {'key': 'EPAP', 'x_field': True},
    ]

    def test_ps_and_epap_multi_x_conflict(self):
        fields = self.fields[:-1] + [{'key': 'EPAP', 'multi_x_field': True}]
        self.assertBuildFails("may not both be enabled with 'multi_x_field'", fields=fields)

    def test_epap_calculated_when_missing(self):
        rows = make_rows(3, Excl=['E', 'E', 'E'], EPR=[1, 2, 3])
        regression = self.build(rows=rows, fields=self.fields, filters={'ps': '*'})
        self.assertIn("'EPAP' not in data file", self.output)
        self.assertEqual(list(regression.df['EPAP'].round(6)), [6.0, 5.2, 4.4])
        self.assertTrue(regression._is_field_enabled('EPAP'))

    def test_epap_disabled_with_single_ps_value(self):
        regression = self.build(fields=self.fields)
        self.assertFalse(regression._is_field_enabled('EPAP'))
        self.assertIn("Disabled 'EPAP'", self.output)

    def test_epap_disabled_without_ps(self):
        fields = BASE_FIELDS + [{'key': 'EPAP', 'x_field': True}]
        regression = self.build(fields=fields)
        self.assertFalse(regression._is_field_enabled('EPAP'))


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
        return rows

    def test_column_and_name_defaults(self):
        self.assertEqual(Field.from_config({'key': 'PS'}).column, 'PS')
        field = Field.from_config({'key': 'PS', 'column': 'EPR'})
        self.assertEqual((field.column, field.name, field.filter_key), ('EPR', 'EPR', 'ps'))

    def test_bilevel_columns(self):
        regression = self.build(rows=self.bilevel_rows(), fields=self.bilevel_fields,
                                filters={'min_pressure': 11.1, 'ps': '*'})
        self.assertEqual(list(regression.df['Pressure']), [11.2, 11.4])
        self.assertEqual(list(regression.df['PS']), [4, 5])
        self.assertIn("calculating from 'IPAP' and 'PS'", self.output)
        self.assertEqual(list(regression.df['EPAP'].round(6)), [7.2, 6.4])
        self.assertEqual(regression.pressure_name, 'IPAP')

    def test_bilevel_epap_from_csv(self):
        rows = self.bilevel_rows()
        for row in rows:
            row['EPAP'] = 6.5
        regression = self.build(rows=rows, fields=self.bilevel_fields)
        self.assertFalse(regression.calculate_epap)
        self.assertEqual(list(regression.df['EPAP']), [6.5] * 3)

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
        self.assertIn("Imputed 3 rows missing 'Wt' with last known value", self.output)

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
        self.assertIn("in column 'Wt'", self.output)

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


class TestRepoConfig(unittest.TestCase):
    def test_config_fields_and_filters_parse(self):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), default_config_file)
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
        self.assertEqual({config_key for _, config_key, _, _ in filters}, set_keys)


if __name__ == '__main__':
    unittest.main()
