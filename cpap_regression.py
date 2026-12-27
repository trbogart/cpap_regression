import argparse
import math
import random
import re
import sys
import warnings
from dataclasses import dataclass
from itertools import islice

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from numpy.polynomial.polynomial import Polynomial
from pandas import DatetimeIndex, DataFrame
from sklearn.linear_model import ARDRegression, BayesianRidge, SGDRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

default_config_file = 'cpap.yaml'


# matches any non-null value (in filters, matches all values including null)
WILDCARD = '*'


@dataclass(frozen=True)
class Field:
    key: str
    column: str  # CSV column (renamed to key when loaded)
    name: str
    title: str
    display_name: str  # used for all output except plot titles (use key instead for configuration errors)
    plot: bool
    y_field: bool
    x_field: bool
    multi_x_field: bool
    discrete: bool
    enabled: bool
    optional: bool
    default: float | str | None
    filter_key: str  # key used for filter config
    exclusion_code: str | None  # Excl code ignored when the field is used by a filter
    duration: bool  # True if the CSV value is a H:MM duration (converted to hours)
    impute: str | None  # 'last' to fill missing values with the last known value (by date)
    encoded: bool  # True if the CSV value is a string code (used for filtering and to create value fields)
    value_fields: tuple[tuple[tuple[str | None, ...], Field], ...]  # (codes, 0/1 field) created from an encoded field
    create_unknown_fields: bool  # True to create a value field for each unmapped non-null code

    @property
    def active(self) -> bool:
        return self.enabled and (self.y_field or self.x_field or self.multi_x_field)

    @property
    def multi_y_field(self) -> bool:
        return self.y_field and not self.multi_x_field

    @classmethod
    def from_config(cls, field_config: dict):
        key = field_config['key']
        column = field_config.get('column') or key
        name = field_config['name'] if 'name' in field_config else column
        title = field_config['title'] if 'title' in field_config else name
        # defaults to name, with the column in parentheses if different
        display_name = field_config.get('display_name') or (name if name == column else f'{name} ({column})')
        plot = field_config['plot'] if 'plot' in field_config else True
        y_field = field_config['y_field'] if 'y_field' in field_config else False
        x_field = field_config['x_field'] if 'x_field' in field_config else False
        multi_x_field = field_config['multi_x_field'] if 'multi_x_field' in field_config else False
        discrete = field_config['discrete'] if 'discrete' in field_config else False
        enabled = field_config['enabled'] if 'enabled' in field_config else True
        optional = field_config['optional'] if 'optional' in field_config else False
        default = field_config['default'] if 'default' in field_config else None
        if optional and default is not None:
            raise ValueError(f"Field '{key}': 'optional' and 'default' may not both be set")
        filter_key = field_config.get('filter_key') or key.lower()
        exclusion_code = field_config.get('exclusion_code')
        if exclusion_code is not None and (not isinstance(exclusion_code, str) or len(exclusion_code) != 1):
            raise ValueError(f"Field '{key}': 'exclusion_code' must be a single character")
        duration = field_config.get('duration', False)
        impute = field_config.get('impute')
        if impute not in (None, 'last'):
            raise ValueError(f"Field '{key}': 'impute' must be 'last'")
        create_unknown_fields = field_config.get('create_fields_for_unknown_encoded_values', False)
        # encoded_values and create_fields_for_unknown_encoded_values imply encoded
        encoded = (field_config.get('encoded', False) or 'encoded_values' in field_config
                   or create_unknown_fields)
        if encoded:
            if y_field or x_field or multi_x_field:
                raise ValueError(f"Field '{key}': encoded fields may not use 'y_field', 'x_field', or 'multi_x_field' "
                                 f"('x_field' and 'multi_x_field' may be set for individual values)")
            if duration:
                raise ValueError(f"Field '{key}': 'encoded' and 'duration' may not both be set")
            if default is not None:
                default = str(default)
        value_fields = ()
        if 'encoded_values' in field_config:
            value_fields = cls._parse_values(key, name, plot, optional, default, create_unknown_fields,
                                             field_config['encoded_values'], field_config.get('display_name'))
        return cls(key, column, name, title, display_name, plot, y_field, x_field, multi_x_field, discrete, enabled,
                   optional, default, filter_key, exclusion_code, duration, impute, encoded, value_fields,
                   create_unknown_fields)

    value_options = {'value', 'key', 'name', 'title', 'display_name', 'plot', 'x_field', 'multi_x_field', 'discrete',
                     'enabled'}

    @classmethod
    def _parse_values(cls, base_key: str, base_name: str, base_plot: bool, optional: bool, default: str | None,
                      create_unknown_fields: bool,
                      values_config: list[dict],
                      base_display_name: str | None) -> tuple[tuple[tuple[str | None, ...], Field], ...]:
        def error(message: str):
            raise ValueError(f"Field '{base_key}': {message}")

        if not isinstance(values_config, list) or not values_config:
            error("'encoded_values' must be a non-empty list")

        value_fields = []
        all_codes = set()
        for value_config in values_config:
            if not isinstance(value_config, dict) or 'value' not in value_config:
                error(f"each entry in 'encoded_values' must include 'value': {value_config}")
            unknown = [str(option) for option in value_config if option not in cls.value_options]
            if unknown:
                error(f"unsupported option in 'encoded_values': {', '.join(unknown)}")

            value = value_config['value']
            codes = []
            for code in value if isinstance(value, list) else [value]:
                # YAML converts unquoted yes, no, on, off, true, and false to booleans
                if code is not None and (isinstance(code, bool) or not isinstance(code, (str, int, float))):
                    error(f"'value' must be a string or a list of strings (quote values like 'yes' or 'no'): {value}")
                code = None if code is None else str(code).strip()
                if code in all_codes:
                    error(f"duplicate value in 'encoded_values': {'~' if code is None else code}")
                all_codes.add(code)
                codes.append(code)
            if not codes:
                error("'value' may not be an empty list")
            if value_config.get('key') is None and (isinstance(value, list) or codes[0] in (None, WILDCARD)):
                error(f"'key' is required if 'value' is ~, '{WILDCARD}', or a list: {value_config}")
            value_field = cls._value_field(base_key, base_name, base_plot, codes[0], value_config, base_display_name)
            value_fields.append((tuple(codes), value_field))

        if None in all_codes and default is not None:
            error("'encoded_values' may not include null if the field has a default")
        if None in all_codes and not optional:
            error("'encoded_values' may only include null if the field is optional")
        if WILDCARD in all_codes and create_unknown_fields:
            error(f"'create_fields_for_unknown_encoded_values' may not be used with a '{WILDCARD}' value")
        return tuple(value_fields)

    @classmethod
    def _value_field(cls, base_key: str, base_name: str, base_plot: bool, code: str | None,
                     value_config: dict, base_display_name: str | None = None) -> Field:
        """Create a 0/1 field for an encoded field. The code is only used if key isn't set."""
        key = value_config.get('key')
        display_name = None
        if key is None:
            key = f'{base_key} {code}'
            name = f'{base_name} {code}'
        else:
            key = str(key)
            name = key
            if key == base_key:  # may reuse the base field's key
                name = base_name
                # a different name replaces the base field's display name
                display_name = None if 'name' in value_config else base_display_name
        return cls.from_config({'name': name, 'display_name': display_name, 'plot': base_plot, 'x_field': True,
                                'discrete': True, **value_config, 'key': key})

    @property
    def has_value_fields(self) -> bool:
        return self.create_unknown_fields or bool(self.value_fields)


@dataclass(frozen=True)
class Range:
    """Range of numbers, used for filters. Also used for single values (low == high) and limits (one infinite end)."""
    low: float = -math.inf
    high: float = math.inf
    include_low: bool = True
    include_high: bool = True

    number_pattern = r'[+-]?(?:\d+\.?\d*|\.\d+)'

    @classmethod
    def parse(cls, value: float | str) -> 'Range | None':
        """Parse a number, range (min-max, inclusive), or limit (>, >=, <, or <= prefix). Returns None if invalid."""
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return cls(value, value) if math.isfinite(value) else None
        if not isinstance(value, str):
            return None
        if match := re.fullmatch(rf'\s*({cls.number_pattern})\s*(?:-\s*({cls.number_pattern})\s*)?', value):
            low = float(match[1])
            high = low if match[2] is None else float(match[2])
            return cls(low, high) if low <= high else None
        if match := re.fullmatch(rf'\s*([<>])(=?)\s*({cls.number_pattern})\s*', value):
            limit, inclusive = float(match[3]), bool(match[2])
            return cls(low=limit, include_low=inclusive) if match[1] == '>' else cls(high=limit, include_high=inclusive)
        return None

    def matches(self, values: pd.Series) -> pd.Series:
        """Missing values never match."""
        return ((values >= self.low if self.include_low else values > self.low)
                & (values <= self.high if self.include_high else values < self.high))


@dataclass(frozen=True)
class Filter:
    """
    Field-based filter. A value is included if it matches any of includes and none of excludes, which contain
    ranges (or string codes for encoded fields), None for missing values, or '*' for all values (including missing).
    """
    field: Field
    value: float | str | list  # configured value
    includes: tuple[Range | str | None, ...]
    excludes: tuple[Range | str, ...]

    def matches(self, values: pd.Series) -> pd.Series:
        return self._matches_any(values, self.includes) & ~self._matches_any(values, self.excludes)

    @staticmethod
    def _matches_any(values: pd.Series, items: tuple[Range | str | None, ...]) -> pd.Series:
        matches = pd.Series(False, index=values.index)
        for item in items:
            if item == WILDCARD:
                matches |= True
            elif item is None:
                matches |= values.isna()
            elif isinstance(item, Range):
                matches |= item.matches(values)
            else:
                matches |= values.isin([item])
        return matches

    @property
    def bounds(self) -> tuple[float, float]:
        """Lowest and highest included numbers (infinite if there is no limit), ignoring excludes."""
        ranges = [item if isinstance(item, Range) else Range() for item in self.includes if item is not None]
        return min((r.low for r in ranges), default=-math.inf), max((r.high for r in ranges), default=math.inf)


class Regression:
    def __init__(self, config_filename: str):
        with open(config_filename, 'r') as file:
            # Use safe_load to avoid executing arbitrary code from the file
            self.config = yaml.safe_load(file)

        # defer logging until the date range (and log filename) is known
        self.log_file = None
        self.defer_logging = True
        self.deferred_logs = []

        self.all_fields = [Field.from_config(field_config) for field_config in self.config['fields']]
        self._set_enabled_fields([field for field in self.all_fields if field.active])

        # value fields are created from encoded fields after filtering
        self.encoded_fields = [field for field in self.all_fields if field.enabled and field.has_value_fields]
        value_field_keys = set()
        for base_field in self.encoded_fields:
            for _, value_field in base_field.value_fields:
                self._check_value_field_key(base_field, value_field, value_field_keys)

        # Pressure is always required, even if it isn't a configured field
        pressure_field = self._find_field('Pressure')
        self.pressure_column = pressure_field.column if pressure_field else 'Pressure'
        self.pressure_name = pressure_field.display_name if pressure_field else 'Pressure'

        # multi x fields are redundant if at least this much of their variance is explained by better fitting fields
        redundancy_config = self.config.get('multi_x_redundancy') or {}
        max_r2 = redundancy_config.get('max_r2')
        self.max_redundancy_r2: float = 0.9 if max_r2 is None else max_r2
        if not 0 < self.max_redundancy_r2 <= 1:
            self._error(f"Invalid 'multi_x_redundancy' max_r2 (must be > 0 and <= 1): {self.max_redundancy_r2}")

        self.num_days = None  # will be calculated later

        filter_config = self.config.get('filter') or {}
        self.filters = self._parse_filters(filter_config)

        # fields to read and validate: active fields, encoded fields used to create value fields, and filter fields
        # (which don't need to be x or y fields)
        self.filter_fields = list(dict.fromkeys(field_filter.field for field_filter in self.filters))
        self.loaded_fields = list(dict.fromkeys(self.enabled_fields + self.encoded_fields + self.filter_fields))

        # CSV column -> field key, starting with required fields
        columns = {'Date': 'Date', self.pressure_column: 'Pressure', 'Excl': 'Excl'}

        def add_column(new_field: Field):
            key = columns.setdefault(new_field.column, new_field.key)
            if key != new_field.key:
                self._error(f"Fields '{key}' and '{new_field.key}' may not both use column '{new_field.column}'")

        for field in self.loaded_fields:
            if field.key == 'Day' or field.key == 'DateTime':
                pass  # calculated from Date, which is always included
            else:
                add_column(field)

        # Usage is always required (to ignore rows without it), even if it isn't otherwise loaded
        usage_field = self._find_field('Usage')
        usage_column = usage_field.column if usage_field else 'Usage'
        usage_loaded = usage_column in columns
        usage_key = columns.setdefault(usage_column, 'Usage')

        data_file = self.config['data_file']
        self._log(f'Reading data file {data_file}')

        # read encoded fields as strings, so numeric codes aren't converted (e.g. '1' to 1.0)
        string_fields = [field for field in self.loaded_fields if field.encoded]
        self.df = pd.read_csv(data_file, usecols=list(columns),
                              dtype={field.column: 'string' for field in string_fields}).rename(columns=columns)
        self._check_no_data()

        # ignore rows with blank usage (e.g. prefilled future settings) before calculating dates or imputing
        has_usage = self.df[usage_key].astype('string').str.strip().fillna('') != ''
        num_ignored = int((~has_usage).sum())
        if num_ignored:
            self.df = self.df[has_usage].copy()
            self._log(f'Ignored {self._rows_string(num_ignored)} with blank {usage_column}')
            self._check_no_data()
        if not usage_loaded:
            self.df = self.df.drop(columns=usage_key)

        for field in string_fields:
            # blank values are missing
            self.df[field.key] = self.df[field.key].str.strip().replace('', pd.NA)

        self.df['DateTime'] = pd.to_datetime(self.df['Date'], format='%m/%d/%Y')
        min_date = self.df['DateTime'].min()
        self.df['Day'] = (self.df['DateTime'] - min_date).dt.days
        self.df['Date'] = self.df['DateTime'].dt.strftime('%Y-%m-%d')
        self.df = self.df.sort_values(by='DateTime')

        # impute (in date order) before any filtering, so the last known value may come from any earlier row
        for field in self.loaded_fields:
            if field.impute == 'last' and field.key in self.df:
                self.df[field.key], num_imputed = self._impute_last(self.df[field.key], field.duration,
                                                                             field.encoded)
                if num_imputed:
                    self._log(f"Imputed {self._rows_string(num_imputed)} missing {field.display_name} "
                              f"with last known value")

        # defaults are applied after imputing (e.g. for missing values before the first known value)
        default_values = {field.key: field.default for field in self.loaded_fields if field.default is not None}
        if default_values:
            self.df.fillna(default_values, inplace=True)

        self.min_date_time, self.max_date_time, self.num_days = self._filter_dates()
        orig_count = len(self.df)  # initial count (to track dropped rows)

        # Dates have to be known before creating log file
        if self.config['stats']['enabled'] and self.config['save_logs']:
            self.log_file = open(self._log_filename(), 'w')
        else:
            self.log_file = None
        self.defer_logging = False

        # log date filter messages after date range calculated
        for msg in self.deferred_logs:
            self._log(msg)
        self.deferred_logs.clear()

        date_string = f'{self.min_date_time.strftime('%Y-%m-%d')} and {self.max_date_time.strftime('%Y-%m-%d')}'
        self._log(f'N={orig_count} between {date_string} ({self.num_days} days)')

        if orig_count < self.num_days:
            actual_dates = set(self.df['DateTime'])
            missing_dates = []
            for day in range(self.num_days):
                date_time = self.min_date_time + pd.Timedelta(days=day)
                if date_time not in actual_dates:
                    missing_dates.append(date_time.strftime('%Y-%m-%d'))
            self._log_dates(missing_dates, 'Missing')

        self.tags = [self.config['tag']] if self.config['tag'] else []

        if isinstance(self.df['Excl'].dtype, pd.StringDtype):
            # ignore exclusion codes handled by explicit filters if Excl column is not empty
            # other exclusion codes are never ignored
            ignored_codes = {field.exclusion_code for field in self.filter_fields if field.exclusion_code}
            if filter_config.get('allow_apap'):
                ignored_codes.add('A')  # special case: APAP can't be filtered with a field
            if len(ignored_codes) > 0:
                codes = f'[{''.join(sorted(ignored_codes))}]'
                self.df['Excl'] = self.df['Excl'].str.replace(codes, '', regex=True)

            # drop rows with any non-ignored exclusion codes
            filtered_df = self.df[self.df['Excl'].isna() | self.df['Excl'].str.strip().eq('')]
            self._filter(filtered_df, "with 'Excl'")

        # drop Excl, no longer needed
        self.df = self.df.drop(columns='Excl')

        self.df['Pressure'] = pd.to_numeric(self.df['Pressure'], errors='coerce')
        filtered_df = self.df.dropna(subset=['Pressure'])
        self._filter(filtered_df, f'with non-numeric {self.pressure_name}')

        # convert duration fields from H:MM to float hours (invalid durations become NaN and are validated below)
        for field in self.loaded_fields:
            if field.duration and field.key in self.df:
                self.df[field.key] = self._duration_to_hours(self.df[field.key])

        # convert all remaining columns (including filter fields) to numeric values (unless encoded), raising any error
        invalid_data = False
        for field in self.loaded_fields:
            if not field.encoded:
                self.df[field.key] = pd.to_numeric(self.df[field.key], errors='coerce')
            isna = self.df[field.key].isna()

            if not field.optional and isna.any():
                invalid_dates = list(self.df[isna]['Date'])
                self._log_dates(invalid_dates, 'Invalid data in', f'for {field.display_name}')
                invalid_data = True
        if invalid_data:
            self._error()

        date_counts = self.df['Date'].value_counts()
        if date_counts.iloc[0] > 1:
            self._error(f'Duplicate Date: {date_counts.index[0]}')

        # Pressure from the CSV is the (true) average pressure. Valid pressures are pressure_buckets offset plus an
        # integer multiple of size. Filtering uses true values; afterward pressures are converted to the nearest
        # valid pressure, and min_pressure, max_pressure, last_pressure, etc. are all valid pressures.
        # EPAP and PS/EPR are also converted after filtering (see _convert_pressures).
        buckets_config = self.config.get('pressure_buckets') or {}
        self.pressure_offset: float = buckets_config.get('offset') or 0.0
        self.pressure_size: float = buckets_config.get('size') or 0.2
        if self.pressure_size <= 0:
            self._error(f"Invalid 'pressure_buckets' size: {self.pressure_size}")
        # display enough decimals to distinguish valid pressures (at least 1)
        self.pressure_decimals = max(1, *(len(f'{v:g}'.partition('.')[2])
                                          for v in (self.pressure_offset, self.pressure_size)))

        # calculated fields
        # get last pressure before config filtering so next pressure logic will work correctly
        self.last_pressure: float | None = None
        if self.config['next_pressure']['enabled']:
            self.last_pressure = self._to_valid_pressure(self.df['Pressure'].iloc[-1])

        # filter by config, in config order (Pressure filters apply to true values)
        for field_filter in self.filters:
            self._apply_filter(field_filter)

        # convert to valid pressures after filtering
        self._convert_pressures()

        # strip outliers (if enabled)
        self._outliers()

        # fields (and descriptions) with only 1 value after filtering
        self.single_values: dict[Field, str] = {}

        # replace encoded fields with value fields, after filtering so only remaining values are used
        self._create_value_fields(value_field_keys)

        self._log()
        self._log_unused_fields()
        self._disable_single_value_fields()

        self._set_valid_pressures()

        self.center_pressure = (self.min_pressure + self.max_pressure) / 2

        self.dropped_date: DatetimeIndex | None = None
        self.dropped_pressure: float | None = None
        self.df_tomorrow = self.df
        if filter_config.get('max_days') and self.num_days == filter_config.get('max_days'):
            # at maximum number of days, but first day may be missing or invalid
            # note: can't just check self.min_date_time first because it can also be set by min_date config
            if self.df.at[self.df.index[0], 'DateTime'] == self.min_date_time:
                # noinspection PyTypeChecker
                self.dropped_pressure = self.df.at[self.df.index[0], 'Pressure']
                # noinspection PyTypeChecker
                self.dropped_date: str = self.df.at[self.df.index[0], 'Date']
                self.df_tomorrow = self.df.iloc[1:]

    def _set_valid_pressures(self):
        """
        Set valid pressures (including the first and last as min and max pressure), from the Pressure filter if it has
        limits, otherwise from the data and last pressure. Pressures not included by the filter are never valid,
        unless a remaining true pressure was converted to it. Clears last pressure if it isn't valid.
        """
        # not set if Pressure is disabled
        pressure_filter = next((f for f in self.filters if f.field.key == 'Pressure'), None)
        low, high = pressure_filter.bounds if pressure_filter else (-math.inf, math.inf)
        pressures = self.df['Pressure']

        def get_allowed(values: list[float]) -> list[float]:
            if not pressure_filter:
                return values
            series = pd.Series(values, dtype=float)
            return list(series[pressure_filter.matches(series) | series.isin(pressures)])

        if self.last_pressure is not None and not get_allowed([self.last_pressure]):
            self._log(f"Last pressure ({self._pressure_string(self.last_pressure)}) not included by "
                      f"'{pressure_filter.field.filter_key}' filter ({pressure_filter.value})")
            self.last_pressure = None

        known_pressures = [pressures.min(), pressures.max()]
        if self.last_pressure is not None:
            known_pressures.append(self.last_pressure)
        min_pressure = self._to_valid_pressure(low) if math.isfinite(low) else min(known_pressures)
        max_pressure = self._to_valid_pressure(high) if math.isfinite(high) else max(known_pressures)

        num_pressures = int(round((max_pressure - min_pressure) / self.pressure_size)) + 1
        self.valid_pressures = get_allowed([self._to_valid_pressure(min_pressure + i * self.pressure_size)
                                            for i in range(num_pressures)])
        self.min_pressure: float = self.valid_pressures[0]
        self.max_pressure: float = self.valid_pressures[-1]

    def _set_enabled_fields(self, enabled_fields: list[Field]):
        self.enabled_fields = enabled_fields
        self.y_fields = [field for field in self.enabled_fields if field.y_field]
        self.x_fields = [field for field in self.enabled_fields if field.x_field]
        self.multi_x_fields = [field for field in self.enabled_fields if field.multi_x_field]
        self.multi_y_fields = [field for field in self.enabled_fields if field.multi_y_field]

    def _find_field(self, key: str) -> Field | None:
        return next((field for field in self.all_fields if field.key == key), None)

    def _is_field_enabled(self, key: str) -> bool:
        return any(field.key == key for field in self.enabled_fields)

    def _check_value_field_key(self, base_field: Field, value_field: Field, value_field_keys: set[str]):
        """Raise an error if the key is already used, except by its own base field (which it replaces)."""
        key = value_field.key
        used_keys = {field.key for field in self.all_fields if field is not base_field}
        used_keys |= {'Date', 'DateTime', 'Day', 'Pressure', 'Excl'}
        if key in value_field_keys or key in used_keys:
            self._error(f"Duplicate field '{key}' in values for '{base_field.key}'")
        value_field_keys.add(key)

    def _create_value_fields(self, value_field_keys: set[str]):
        """
        Replace each encoded field with 0/1 value fields. Missing values are 0 unless null is mapped.
        Raises an error for unmapped non-null values, unless there is a wildcard or
        create_fields_for_unknown_encoded_values is set.
        """
        new_fields = []
        for base_field in self.encoded_fields:
            column = self.df[base_field.key]
            value_fields = list(base_field.value_fields)
            mapped_codes = {code for codes, _ in value_fields for code in codes}
            unmapped = column.notna() & ~column.isin([code for code in mapped_codes if code is not None])

            if unmapped.any() and WILDCARD not in mapped_codes:
                unmapped_codes = sorted(column[unmapped].unique())
                if not base_field.create_unknown_fields:
                    self._log_dates(list(self.df[unmapped]['Date']), 'Unknown value in',
                                    f'for {base_field.display_name} ({', '.join(unmapped_codes)})')
                    self._error()
                for code in unmapped_codes:
                    # noinspection PyProtectedMember
                    value_field = Field._value_field(base_field.key, base_field.name, base_field.plot, code, {})
                    self._check_value_field_key(base_field, value_field, value_field_keys)
                    value_fields.append(((code,), value_field))

            # may replace the base field if a value field uses the same key
            self.df = self.df.drop(columns=base_field.key)
            if column.nunique(dropna=False) < 2:
                # every value field would also have only 1 value
                self._add_single_value(base_field, column)
                continue
            for codes, value_field in value_fields:
                if not value_field.active:
                    continue
                matches = column.isin([code for code in codes if code is not None and code != WILDCARD])
                if WILDCARD in codes:
                    matches |= unmapped
                if None in codes:
                    matches |= column.isna()
                self.df[value_field.key] = matches.astype(float)
                new_fields.append(value_field)

        self._set_enabled_fields(self.enabled_fields + new_fields)

    def _add_single_value(self, field: Field, column: pd.Series):
        values = column.dropna().unique()
        if len(values) == 0:
            value = 'missing'
        else:
            value = values[0] if isinstance(values[0], str) else f'{values[0]:g}'
        self.single_values[field] = f'{field.display_name} = {value}'

    def _log_unused_fields(self):
        """Log disabled fields, and enabled fields that aren't used for statistics or filtering."""
        disabled = []
        unused = []
        for field in self.all_fields:
            if not field.enabled:
                disabled.append(field)
                continue
            if not field.active and not field.has_value_fields and field not in self.filter_fields:
                unused.append(field)
            for _, value_field in field.value_fields:
                if not value_field.enabled:
                    disabled.append(value_field)
                elif not value_field.active:
                    unused.append(value_field)
        for desc, fields in (('Disabled', disabled), ('Unused', unused)):
            if fields:
                self._log(f'{desc} fields: {', '.join(sorted(field.display_name for field in fields))}')

    def _disable_single_value_fields(self):
        """Log all fields used for statistics or filtering with only 1 value, and exclude them from statistics."""
        for field in dict.fromkeys(self.enabled_fields + self.filter_fields):
            # encoded fields with value fields have already been replaced
            if not field.has_value_fields and self.df[field.key].nunique() < 2:
                self._add_single_value(field, self.df[field.key])
        if self.single_values:
            self._log(f'Fields with only 1 value: {', '.join(sorted(self.single_values.values()))}')
            self._set_enabled_fields([field for field in self.enabled_fields if field not in self.single_values])

    def _filter(self, filtered_df: DataFrame, desc: str):
        if len(filtered_df) != len(self.df):
            new_dates = set(filtered_df['DateTime'])
            dropped_dates = self.df[~self.df['DateTime'].isin(new_dates)]['Date'].to_list()
            self._log_dates(dropped_dates, 'Dropped', desc)
            self.df = filtered_df
            self._check_no_data()

    def _log_dates(self, dates: list[str], prefix: str, desc: str | None = None):
        num_dates = len(dates)
        if num_dates > 0:
            msg_list = [prefix, self._rows_string(num_dates)]

            if self.num_days:
                pct = 100 * num_dates / self.num_days
                msg_list.append(f'({pct:.1f}%)')
            if desc:
                msg_list.append(desc)

            msg = f'{' '.join(msg_list)}: {', '.join(dates)}'
            self._log(msg)

    def _check_no_data(self):
        if len(self.df) == 0:
            self._error('No data')

    def run(self):
        date_string = f'{self.df.at[self.df.index[0], 'Date']} and {self.df.at[self.df.index[-1], 'Date']}'
        self._log()
        self._log_fields()
        self._log(f'\nN={len(self.df)} ({100 * len(self.df) / self.num_days:.1f}%) between {date_string}')
        self._pressure_counts()
        self._stats()
        self._next_pressure()

    def _stats(self):
        if self.config['stats']['enabled']:
            if len(self.df) <= 2:
                self._log(f'\nInsufficient data for stats (N={len(self.df)})')
                return

            self._all_correlations()

            # Correlations, linear, and quadratic regressions
            self._linear_quadratic()

            if not self.multi_x_fields:
                return  # nothing to regularize

            # Elastic Net to regularize multi_x_fields
            self._elastic_net()

            # Bayesian Ridge to regularize multi_x_fields
            self._bayesian_ridge()

            # ARD Regression to regularize multi_x_fields
            self._ard()

    def _log_fields(self):
        """List the fields used for statistics."""
        for desc, fields in (('Y', self.y_fields), ('X', self.x_fields), ('Multi X', self.multi_x_fields)):
            names = [field.display_name for field in fields]
            self._log(f'{desc} fields: {', '.join(sorted(names)) or 'None'}')

    def _pressure_counts(self):
        def print_summary(df, prefix: str = ''):
            avg_pressure = df['Pressure'].mean()
            self._log(f'{prefix}Mean {self.pressure_name}: {self._mean_pressure_string(avg_pressure)}')

            if self.config['pressure_counts']['pressure_date_correlation'] and self.df['Pressure'].nunique() > 1:
                correl: float = np.corrcoef(df['Pressure'], df['Day'])[0, 1]
                self._log(
                    f'{prefix}Correlation between {self.pressure_name} and Date: '
                    f'{self._get_correlation_string(correl)}')

        if self.config['pressure_counts']['enabled']:
            self._log(f'{self.pressure_name} Counts:')
            for pressure in self.valid_pressures:
                data_for_pressure = self.df[self.df['Pressure'] == pressure]
                dates = data_for_pressure['Date']
                max_dates = self.config['pressure_counts']['max_dates']
                if max_dates and len(dates) > max_dates:
                    half = max_dates // 2
                    dates_str = list(dates)[:half]
                    dates_str.append('...')
                    dates_str.extend(dates[-half:])
                else:
                    dates_str = dates

                self._log(f'- {self._pressure_string(pressure)} ({len(dates)} count): {', '.join(dates_str)}')

            print_summary(self.df)
        elif self.dropped_pressure is not None:
            self._log(f'Will drop {self.dropped_date} '
                      f'({self.pressure_name} {self._pressure_string(self.dropped_pressure)}) tomorrow')
            print_summary(self.df_tomorrow, '- ')
        else:
            self._log('Will not drop a row tomorrow')

    def _mean_pressure_string(self, avg_pressure: float) -> str:
        center_diff = avg_pressure - self.center_pressure
        if center_diff >= 0:
            suffix = f' ({center_diff :.3f} above center: {self._pressure_string(self.center_pressure)})'
        else:
            suffix = f' ({-center_diff:.3f} below center: {self._pressure_string(self.center_pressure)})'

        return f'{avg_pressure:.3f}{suffix}'

    def _next_pressure(self):
        # calculate next pressure
        # priority is:
        # 1 - last pressure if either min or max and count is 0 (implying data was invalid, to avoid pressure "falling off")
        # 2 - dropped pressure if either min or max and new count will be 0 (to avoid pressure "falling off")
        # 3 - min pressure if count is 0 (will be able to remove lower limit from pressure filter)
        # 4 - max pressure if count is 0 (will be able to remove upper limit from pressure filter)
        # 5 - select lowest adjusted weight
        #     - base weight is count (or total usage scaled to 1.0/night average if weighted by usage)
        #     - subtract last_pressure_boost for most recent pressure
        #     - add random Gaussian number with random_sigma
        #     - add distance from pressure that would center pressure multiplied by center_weight

        if not self.config['next_pressure']['enabled']:
            return

        df = self.df_tomorrow

        pressure_counts = df['Pressure'].value_counts()
        extreme_pressures = {self.min_pressure, self.max_pressure}

        def is_zero_extreme(pr: float | None) -> bool:
            return pr is not None and pr in extreme_pressures and pressure_counts.get(pr, 0) == 0

        # extreme pressure with zero count will always be prioritized, but last pressure or dropped pressure
        # may not be locked with the pressure filter (only matters if both extreme counts are zero)
        next_pressure = best_score = float('inf')
        if is_zero_extreme(self.last_pressure):
            next_pressure = self.last_pressure
            best_score = float('-inf')
        elif self.dropped_pressure is not None and is_zero_extreme(self.dropped_pressure):
            next_pressure = self.dropped_pressure
            best_score = float('-inf')

        # pressure that will make mean pressure equal to center pressure
        target_pressure = self._to_valid_pressure(self.center_pressure * (len(df) + 1) - df['Pressure'].sum())

        if self.config['next_pressure']['verbose']:
            self._log(
                f'\n{self.pressure_name} that would move mean {self.pressure_name} to center '
                f'({self._pressure_string(self.center_pressure)}): {self._pressure_string(target_pressure)}')
            self._log(f'Next pressure scores (choose lowest):')

        last_pressure_boost = self.config['next_pressure']['last_pressure_boost']
        pressure_boosts = self.config['next_pressure']['pressure_boosts']
        center_weight = self.config['next_pressure']['center_weight']
        random_sigma = self.config['next_pressure']['random_sigma']

        for pressure in self.valid_pressures:
            pressure_count = pressure_counts.get(pressure, 0)

            if pressure_count == 0 and pressure in extreme_pressures:
                # always select extreme pressure with zero count
                pressure_boost = float('inf')
            elif last_pressure_boost and pressure == self.last_pressure:
                # otherwise prefer most recent pressure
                pressure_boost = last_pressure_boost
            else:
                pressure_boost = 0

            if pressure_boosts:
                pressure_boost += pressure_boosts.get(pressure, 0)

            if center_weight:
                center_distance = round(abs(pressure - target_pressure) * center_weight, 1)
            else:
                center_distance = 0

            if random_sigma:
                random_adjustment = random.gauss(sigma=random_sigma)
            else:
                random_adjustment = 0

            score = pressure_count + random_adjustment + center_distance - pressure_boost
            if self.config['next_pressure']['verbose']:
                self._log(f'- {self._pressure_string(pressure)}: {score:5.2f} = '
                          f'{pressure_count:2d} count '
                          f'{random_adjustment:+.2f} random '
                          f'{center_distance:+g} center '
                          f'{-pressure_boost:+g} boost')
            if score < best_score:
                next_pressure = pressure
                best_score = score

        self._print_next_pressure(next_pressure)

    def _print_next_pressure(self, next_pressure: float | None):
        if next_pressure is not None:
            tomorrow = (self.max_date_time + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            next_str = self._pressure_string(next_pressure)
            if self.last_pressure is None:
                self._log(f'\nSet {self.pressure_name} to {next_str} for {tomorrow}')
            else:
                last_str = self._pressure_string(self.last_pressure)
                if next_pressure < self.last_pressure:
                    self._log(f'\nDecrease {self.pressure_name} from {last_str} to {next_str} for {tomorrow}')
                elif next_pressure > self.last_pressure:
                    self._log(f'\nIncrease {self.pressure_name} from {last_str} to {next_str} for {tomorrow}')
                else:
                    self._log(f'\nLeave {self.pressure_name} at {next_str} for {tomorrow}')

    def _convert_pressures(self):
        """
        Convert Pressure/IPAP, EPAP, and PS/EPR to the nearest valid pressures. PS/EPR is a difference between
        pressures, so the offset cancels out and only size applies (e.g. 0 is always valid).
        """
        self.df['Pressure'] = self._to_valid_pressure(self.df['Pressure'])
        for key, offset in (('EPAP', self.pressure_offset), ('PS', 0.0)):
            field = self._find_field(key)
            if field in self.loaded_fields and not field.encoded:
                self.df[key] = self._to_valid_pressure(self.df[key], offset)

    def _to_valid_pressure(self, pressure, offset: float | None = None):
        """
        Convert a pressure (scalar or Series) to the nearest valid pressure (offset plus an integer multiple of
        size). Uses the configured offset by default. Ties round up; the small epsilon keeps float error
        (e.g. 7.3 / 0.2 = 36.4999...) from deciding ties. The result is rounded so equal buckets compare equal.
        """
        if offset is None:
            offset = self.pressure_offset
        steps = np.floor((pressure - offset) / self.pressure_size + 0.5 + 1e-9)
        valid = np.round(offset + steps * self.pressure_size, 6)
        return valid if isinstance(valid, pd.Series) else float(valid)

    def _pressure_string(self, pressure: float) -> str:
        return f'{pressure:.{self.pressure_decimals}f}'

    # noinspection PyTypeChecker
    def _filter_dates(self) -> tuple[DatetimeIndex, DatetimeIndex, int]:
        # data already sorted by DateTime, so start with first and last dates
        min_date_time = self.df['DateTime'].iloc[0]
        max_date_time = self.df['DateTime'].iloc[-1]

        filter_config = self.config.get('filter') or {}
        if filter_config.get('max_date'):
            config_max_date = pd.to_datetime(filter_config.get('max_date'))
            if config_max_date < max_date_time:
                max_date_time = config_max_date
                filtered_df = self.df.drop(self.df[self.df['DateTime'] > max_date_time].index)
                desc = f"after 'max_date' ({max_date_time.strftime('%Y-%m-%d')})"
                self._filter(filtered_df, desc)
            else:
                self._log(f"Dropped 0 rows for 'max_date' ({max_date_time.strftime('%Y-%m-%d')})")

        if filter_config.get('min_date'):
            config_min_date = pd.to_datetime(filter_config.get('min_date'))
            if config_min_date > min_date_time:
                min_date_time = config_min_date
                filtered_df = self.df.drop(self.df[self.df['DateTime'] < min_date_time].index)
                desc = f"before 'min_date' ({min_date_time.strftime('%Y-%m-%d')})"
                self._filter(filtered_df, desc)
            else:
                self._log(f"Dropped 0 rows for 'min_date' ({min_date_time.strftime('%Y-%m-%d')})")

        num_days = (max_date_time - min_date_time).days + 1
        if filter_config.get('max_days'):
            max_days = filter_config.get('max_days')
            if max_days < num_days:
                num_days = max_days
                min_date_time = max_date_time - pd.Timedelta(days=num_days - 1)
                filtered_df = self.df.drop(self.df[self.df['DateTime'] < min_date_time].index)
                desc = f"beyond 'max_days' ({max_days})"
                self._filter(filtered_df, desc)
            else:
                self._log(f"Dropped 0 rows for 'max_days' ({max_days})")

        return min_date_time, max_date_time, num_days

    @staticmethod
    def _rows_string(n: int):
        return f'{n} {'row' if n == 1 else 'rows'}'

    def _error(self, s: str | None = None):
        if self.defer_logging:
            for deferred_log in self.deferred_logs:
                print(deferred_log)
            if s:
                print(s)
        elif s:
            self._log(s)
        sys.exit(1)

    def _log(self, s: str = ''):
        if self.defer_logging:
            self.deferred_logs.append(s)
        else:
            print(s)
            if self.log_file is not None:
                print(s, file=self.log_file)

    def _outliers(self):
        outliers_config = self.config['outliers']
        if not outliers_config['enabled'] or len(self.df) < outliers_config['min_data']:
            return
        data = self.df[[field.key for field in self.y_fields]]
        # pandas median skips NaN (optional fields)
        median = data.median()
        mad = (data - median).abs().median()
        mod_z_scores = 0.6745 * (data - median) / mad  # scale MAD to match normal distribution
        outliers = np.abs(mod_z_scores) > outliers_config['threshold']
        outlier_rows = outliers.any(axis=1)
        outlier_count: float = outlier_rows.sum()
        pct = 100 * outlier_count / len(self.df)
        self._log(f'Dropped {outlier_count} rows ({pct:.1f}%) with outlier data')

        if outlier_count and outliers_config['verbose']:
            dates = self.df['Date']
            for y_field in self.y_fields:
                outlier_columns = outliers[y_field.key]
                count = outlier_columns.sum()
                if count > 0:
                    filtered_dates = dates[outlier_columns]
                    self._log(f'- {count} rows with outlier {y_field.display_name}: {', '.join(filtered_dates)}')

        self.df = self.df[~outlier_rows]

    @staticmethod
    def _duration_to_hours(values: pd.Series) -> pd.Series:
        """
        Convert durations (fractional hours or H:MM) to float hours (invalid durations become NaN).
        Numeric columns are unchanged.
        """
        if pd.api.types.is_numeric_dtype(values):
            return values
        hours = pd.to_numeric(values, errors='coerce')
        durations = pd.to_timedelta(values.astype('string') + ':00', errors='coerce')
        return hours.fillna(durations.dt.total_seconds() / 3600)

    @classmethod
    def _impute_last(cls, values: pd.Series, duration: bool = False,
                     encoded: bool = False) -> tuple[pd.Series, int]:
        """
        Fill missing values with the last known (valid) value, in the current row order.
        Invalid values (e.g. '--') are not treated as missing: they become NaN so they're reported as invalid.
        Returns the numeric (or string, if encoded) values and the number of values imputed.
        """
        if encoded:
            parsed = values
        elif duration:
            parsed = cls._duration_to_hours(values)
        else:
            parsed = pd.to_numeric(values, errors='coerce')
        missing = values.isna()
        imputed = parsed.where(~missing, parsed.ffill())
        return imputed, int((missing & imputed.notna()).sum())

    # filter config keys that aren't field-based
    special_filters = {'max_days', 'min_date', 'max_date', 'allow_apap'}

    def _parse_filters(self, filter_config: dict) -> list[Filter]:
        """
        Parse field-based filters ([filter_key]: value or list of values). Every key must match a field (even if unset)
        so typos are caught, but filters on disabled fields are otherwise ignored.
        Returns each filter that is set, in config order.
        """
        fields_by_filter_key: dict[str, list[Field]] = {}
        for field in self.all_fields:
            fields_by_filter_key.setdefault(field.filter_key, []).append(field)

        filters = []
        for filter_key, value in (filter_config or {}).items():
            if filter_key in self.special_filters:
                continue

            matches = fields_by_filter_key.get(filter_key, [])
            if not matches:
                self._error(f"Unknown filter '{filter_key}': no field with that filter_key")
            matches = [match for match in matches if match.enabled]
            if not matches:
                if value is not None:
                    self._log(f"Ignored filter '{filter_key}' ({value}): field is disabled")
                continue
            if len(matches) > 1:
                self._error(f"Ambiguous filter '{filter_key}': multiple fields with that filter_key")
            if value is not None:
                filters.append(self._parse_filter(matches[0], value))
        return filters

    def _parse_filter(self, field: Field, value: float | str | list) -> Filter:
        """
        Parse a filter value (or list of values). Values for encoded fields are string codes; other values are numbers,
        ranges, or limits. A '^' prefix excludes the value, and only having exclusions implies '*'.
        """
        prefix = f"Filter '{field.filter_key}'"
        values = value if isinstance(value, list) else [value]
        if not values:
            self._error(f'{prefix} may not be an empty list')

        includes = []
        excludes = []
        for item in values:
            if item is None:
                if not field.optional:
                    self._error(f"{prefix} may only include null if field '{field.key}' is optional: {value}")
                includes.append(None)
                continue

            items = includes
            if isinstance(item, str):
                item = item.strip()
                if item == WILDCARD:
                    includes.append(WILDCARD)
                    continue
                if item.startswith('^'):
                    items = excludes
                    item = item[1:].strip()

            if field.encoded:
                # YAML converts unquoted yes, no, on, off, true, and false to booleans
                if isinstance(item, bool) or not isinstance(item, (str, int, float)):
                    self._error(f"{prefix} must be a string or a list of strings (quote values like 'yes' or 'no'): "
                                f"{value}")
                parsed = str(item)
                if parsed in ('', WILDCARD) or parsed[0] in '<>':
                    self._error(f"{prefix} has an invalid value for encoded field '{field.key}' "
                                f"(limits are not supported): {value}")
            else:
                parsed = Range.parse(item)
                if parsed is None:
                    self._error(f"{prefix} must be a number, range (min-max), limit (>, >=, <, or <= prefix), "
                                f"'{WILDCARD}', or a list of these ('^' prefix to exclude): {value}")
            items.append(parsed)

        # a list includes values matching any item, so overlapping limits (e.g. ['>=5', '<=6']) would include everything
        ranges = [item for item in includes if isinstance(item, Range)]
        for lower in ranges:
            for upper in ranges:
                if (lower.high == math.inf and upper.low == -math.inf
                        and (lower.low < upper.high
                             or lower.low == upper.high and (lower.include_low or upper.include_high))):
                    self._error(f"{prefix} has limits that include all values (use a range or exclude values instead, "
                                f"e.g. '5-6' or ['>=5', '^>6']): {value}")

        return Filter(field, value, tuple(includes or [WILDCARD]), tuple(excludes))

    def _apply_filter(self, field_filter: Filter):
        field = field_filter.field
        filtered_df = self.df[field_filter.matches(self.df[field.key])]
        desc = f"for '{field.filter_key}' ({field_filter.value})"
        if len(self.df) == len(filtered_df):
            self._log(f"Dropped 0 rows {desc}")
        else:
            self._filter(filtered_df, desc)

    def _all_correlations(self):
        if not self.config['all_correlations']['enabled']:
            return

        correlations = []
        config = self.config['all_correlations']
        min_correlation = config['min_correlation']
        num_correlations = config['num_correlations']

        for i, field1 in enumerate(self.enabled_fields):
            for field2 in islice(self.enabled_fields, i):
                # pandas corr uses pairwise complete rows (optional fields may be NaN)
                correlation = self.df[field1.key].corr(self.df[field2.key])
                if np.isnan(correlation):
                    continue
                if not min_correlation or abs(correlation) >= min_correlation:
                    correlations.append((field1, field2, correlation))
        correlations.sort(key=lambda t: abs(t[2]), reverse=True)

        if num_correlations:
            correlations = correlations[:num_correlations]
        self._print_correlation_summary(num_correlations=num_correlations, min_correlation=min_correlation)
        for field1, field2, correlation in correlations:
            names = ' / '.join(sorted([field1.display_name, field2.display_name]))
            self._log(f'- {names}: {self._get_correlation_string(correlation)}')

    def _linear_quadratic(self):
        num_correlations = self.config['correlation']['num_correlations']
        min_correlation = self.config['correlation']['min_correlation']

        for x_field in self.x_fields:
            # distinct non-missing values (at least 2, but a degree d fit needs at least d + 1)
            num_x_values = self.df[x_field.key].nunique()
            calculate_quadratic = num_x_values >= 3
            field_corr_and_r2_scores = []
            for y_field in self.y_fields:
                if x_field != y_field:
                    result = self._linear_quadratic_field(y_field, x_field)
                    if result is not None:
                        field_corr_and_r2_scores.append((y_field, result))
            if self.config['correlation']['enabled']:
                fields_and_correlations = [(y_field, corr) for y_field, (corr, _, _) in field_corr_and_r2_scores]
                fields_and_correlations.sort(key=lambda x: abs(x[1]), reverse=True)

                self._print_correlation_summary(field=x_field,
                                                num_correlations=num_correlations,
                                                min_correlation=min_correlation)
                if num_correlations:
                    fields_and_correlations = fields_and_correlations[:num_correlations]
                for field, correlation in fields_and_correlations:
                    if not min_correlation or abs(correlation) >= min_correlation:
                        self._log(f'- {field.display_name}: {self._get_correlation_string(correlation)}')

            if self.config['r2']['linear']['display']:
                r2_scores = [(y_field, r2_linear) for y_field, (_, r2_linear, _) in field_corr_and_r2_scores]
                self._print_r2(x_field, r2_scores, k=1)
            if self.config['r2']['quadratic']['display'] and calculate_quadratic:
                r2_scores = [(y_field, r2_quadratic) for y_field, (_, _, r2_quadratic) in field_corr_and_r2_scores
                             if r2_quadratic is not None]
                self._print_r2(x_field, r2_scores, k=2)

    def _print_correlation_summary(self,
                                   field: Field | None = None,
                                   num_correlations: int | None = None,
                                   min_correlation: float | None = None):
        s = []
        if num_correlations:
            s.append(f'Top {num_correlations} correlations')
        else:
            s.append('Correlations')
        if field:
            s.append(f'for {field.display_name}')
        else:
            s.append('between all enabled fields')  # for all_correlations
        if min_correlation:
            s.append(f'with magnitude ≥ {min_correlation}')

        self._log(f'\n{' '.join(s)}')

    def _print_r2(self, field: Field, r2_scores: list[tuple[Field, float]], k: int):
        num_scores = self.config['r2']['num_scores']
        min_score = self.config['r2']['min_score']

        s = []
        if self._is_r2_adjusted(k):
            s.append('Adjusted')
        if num_scores:
            s.append(f'Top {num_scores}')
        s.append('Linear' if k == 1 else 'Quadratic')
        s.append(f'R² scores')
        if min_score:
            s.append(f'≥ {min_score}')
            s.append(f'for {field.display_name}')

        self._log(f'\n{' '.join(s)}')
        self._print_field_weights(r2_scores, max_count=num_scores, min_weight=min_score, sort_by_magnitude=False,
                                  print_none=True)

    def _print_field_weights(self, fields_and_weights: list[tuple[Field, float]], prefix: str = '- ',
                             max_count: int | None = None, min_weight: float | None = 0,
                             sort_by_magnitude: bool = True, print_none: bool = False):
        if sort_by_magnitude:
            fields_and_weights.sort(key=lambda x: abs(x[1]), reverse=True)
        else:
            fields_and_weights.sort(key=lambda x: x[1], reverse=True)
        if max_count:
            fields_and_weights = fields_and_weights[:max_count]
        if min_weight:
            if sort_by_magnitude:
                fields_and_weights = [(field, weight) for field, weight in fields_and_weights if
                                      abs(weight) >= min_weight]
            else:
                fields_and_weights = [(field, weight) for field, weight in fields_and_weights if weight >= min_weight]
        elif min_weight == 0:
            fields_and_weights = [(field, weight) for field, weight in fields_and_weights if weight != 0]
        # else min_weight is None, ignore

        if len(fields_and_weights) > 0:
            for field, weight in fields_and_weights:
                self._log(f'{prefix}{field.display_name}: {weight:.3f}')
        elif print_none:
            self._log(f'{prefix}None')

    def _is_r2_adjusted(self, k: int) -> bool:
        assert k in (1, 2)
        config = self.config['r2']['linear'] if k == 1 else self.config['r2']['quadratic']
        return config['adjusted']

    def _r2_score(self, y, y_pred, k: int) -> float:
        r2 = r2_score(y, y_pred)
        if self._is_r2_adjusted(k):
            n = len(y)
            if n - k - 1 <= 0:
                return float('nan')
            return 1 - (1 - r2) * (n - 1) / (n - k - 1)
        return r2

    @staticmethod
    def _poly_fit(x, y, deg: int) -> Polynomial | None:
        # treat RankWarning (insufficient/degenerate data) as a failed fit instead of printing a warning
        with warnings.catch_warnings():
            warnings.simplefilter('error', np.exceptions.RankWarning)
            try:
                return Polynomial.fit(x, y, deg)
            except np.exceptions.RankWarning:
                return None

    # return correlation, linear R2 score, and quadratic R2 score (None if insufficient data for quadratic),
    # or None if there is insufficient data for a linear fit
    def _linear_quadratic_field(self, y_field: Field, x_field: Field) -> tuple[float, float, float | None] | None:
        # drop rows where either field is missing (optional fields)
        xy = self.df[[x_field.key, y_field.key]].dropna()
        x = xy[x_field.key]
        y = xy[y_field.key]
        n_missing = len(self.df) - len(xy)
        missing_str = f', {n_missing} missing' if n_missing else ''

        # a degree d fit needs at least d + 1 distinct x values; correlation also needs non-constant y
        num_unique_x = x.nunique()
        if num_unique_x < 2 or y.nunique() < 2:
            self._log(f'\nSkip {y_field.display_name} vs. {x_field.display_name}: insufficient data '
                      f'(N={len(xy)}, {num_unique_x} distinct {x_field.display_name}{missing_str})')
            return None

        poly1 = self._poly_fit(x, y, 1)
        if poly1 is None:
            self._log(f'\nSkip {y_field.display_name} vs. {x_field.display_name}: '
                      f'poorly conditioned linear fit (N={len(xy)})')
            return None

        r = np.corrcoef(x, y)[0, 1]
        r2_linear = self._r2_score(y, poly1(x), 1)

        poly2 = self._poly_fit(x, y, 2) if num_unique_x >= 3 else None
        r2_quadratic = self._r2_score(y, poly2(x), 2) if poly2 is not None else None

        plot_config = self.config['plot']
        if y_field.plot and x_field.plot and plot_config['enabled']:
            min_r2 = plot_config['min_r2'] if 'min_r2' in plot_config else 0
            plot_linear = plot_config['linear'] and r2_linear >= min_r2
            plot_quadratic = poly2 is not None and plot_config['quadratic'] and r2_quadratic >= min_r2

            if plot_linear or plot_quadratic:
                def show_plot(tags: list[str] | None = None):
                    title_lines = [f'{y_field.title} vs. {x_field.title}']
                    linear_r2_prefix = 'adjusted ' if self._is_r2_adjusted(1) else ''
                    metrics = [f'r = {r:.3f}', f'{linear_r2_prefix}linear R² = {r2_linear:.3f}']
                    if plot_quadratic:
                        quadratic_r2_prefix = 'adjusted ' if self._is_r2_adjusted(2) else ''
                        metrics.append(f'{quadratic_r2_prefix}quadratic R² = {r2_quadratic:.3f}')
                    title_lines.append('\n'.join(metrics))

                    plt.xlabel(x_field.display_name)
                    plt.ylabel(y_field.display_name)
                    plt.title('\n'.join(title_lines))
                    plt.tight_layout()
                    if plot_config['save']:
                        plt.savefig(self._plot_filename(y_field, x_field, tags), bbox_inches='tight')
                    plt.show()

                if x_field.discrete and plot_config['box']:
                    sns.boxplot(data=self.df, x=x_field.key, y=y_field.key, showfliers=False)
                    sns.swarmplot(data=self.df, x=x_field.key, y=y_field.key, color='black', alpha=0.6,
                                  legend=False)
                    show_plot(tags=['box'])

                plt.scatter(x, y)

                polyline = np.linspace(x.min(), x.max(), 100)
                # plot linear regression as dashed line if plot_quadratic but not plot_linear
                linear_linestyle = 'solid' if plot_linear else 'dashed'
                plt.plot(polyline, poly1(polyline), color='blue', linestyle=linear_linestyle)

                # quadratic regression
                if plot_quadratic:
                    c, b, a = poly2.convert().coef

                    # plot minima or maxima of quadratic regression, if in domain
                    x_extrema = -b / (2 * a)
                    if x.min() <= x_extrema <= x.max():
                        plt.axvline(x_extrema, color='red', linestyle='--', linewidth=1)

                    plt.plot(polyline, poly2(polyline), color='red')

                show_plot()

        return r, r2_linear, r2_quadratic

    def _multi_xy(self, y_field: Field, scale_y: bool = True) -> tuple[DataFrame, pd.Series] | None:
        """
        Return scaled multi_x_fields and (optionally scaled) y_field, dropping rows where any of them are missing
        (optional fields). Scaling happens after dropping so each regression is fit on standardized data, and the
        index is preserved so rows stay aligned with self.df. Returns None (and logs) if there is insufficient data.
        Redundant multi_x_fields are excluded, see _select_multi_x_keys.
        """
        x_keys = [field.key for field in self.multi_x_fields]
        data = self.df[list(dict.fromkeys(x_keys + [y_field.key]))].dropna()
        if len(data) < 3:
            n_missing = len(self.df) - len(data)
            self._log(f'- {y_field.display_name}: skipped, insufficient data (N={len(data)}, {n_missing} missing)')
            return None

        x_keys = self._select_multi_x_keys(data, y_field.key)
        x = pd.DataFrame(StandardScaler().fit_transform(data[x_keys]), columns=x_keys, index=data.index)
        y = data[y_field.key]
        if scale_y:
            y = pd.Series(StandardScaler().fit_transform(y.to_frame()).ravel(), name=y_field.key, index=data.index)
        return x, y

    @staticmethod
    def _multi_r2(x: DataFrame, y: pd.Series) -> float:
        """Unadjusted R² score for a linear fit of y using all columns in x (0 if y is constant)."""
        y_centered = y.to_numpy(dtype=float) - y.mean()
        total = (y_centered ** 2).sum()
        if y.nunique() < 2 or total == 0:
            return 0.0
        x_scaled = StandardScaler().fit_transform(x)
        coef = np.linalg.lstsq(x_scaled, y_centered, rcond=None)[0]
        return 1 - ((y_centered - x_scaled @ coef) ** 2).sum() / total

    def _select_multi_x_keys(self, data: DataFrame, y_key: str) -> list[str]:
        """
        Keys for multi_x_fields that aren't redundant, in config order. Repeatedly selects the field that most improves
        the fit for the y field (the first in config order if tied), then drops any remaining fields that are mostly
        explained by the selected fields. Fields are never dropped for a poor fit, which is left to regularization.
        """
        # fields may be constant after dropping rows with missing values
        remaining = [field.key for field in self.multi_x_fields if data[field.key].nunique() > 1]
        selected = []
        while remaining:
            best_key, best_r2 = None, 0.0
            for key in remaining:
                # all candidates add 1 field, so adjusted R² would result in the same order
                r2 = self._multi_r2(data[selected + [key]], data[y_key])
                if best_key is None or (r2 > best_r2 and not np.isclose(r2, best_r2)):
                    best_key, best_r2 = key, r2
            selected.append(best_key)
            # small tolerance so exactly redundant fields are always dropped
            remaining = [key for key in remaining if key != best_key
                         and self._multi_r2(data[selected], data[key]) < self.max_redundancy_r2 - 1e-9]
        return [field.key for field in self.multi_x_fields if field.key in selected]

    def _elastic_net(self):
        config = self.config['elastic_net']
        if config['enabled']:
            self._log(f'\nNon-zero ElasticNet weights with alpha {config['alpha']} '
                      f'and l1_ratio = {config['l1_ratio']}:')
            for y_field in self.multi_y_fields:
                model = SGDRegressor(penalty="elasticnet", alpha=config['alpha'],
                                     l1_ratio=config['l1_ratio'], fit_intercept=True,
                                     random_state=self.config['seed'], max_iter=2000)
                xy = self._multi_xy(y_field)
                if xy is None:
                    continue
                model.fit(*xy)
                self._print_multi_field_weights(y_field, xy[0], model.coef_)

    def _bayesian_ridge(self):
        config = self.config['bayesian_ridge']
        if config['enabled']:
            min_weight = config['min_weight'] if config['min_weight'] else 0
            self._log(f'\nBayesian Ridge weights with magnitude ≥ {min_weight}:')
            for y_field in self.multi_y_fields:
                xy = self._multi_xy(y_field)
                if xy is None:
                    continue
                model = BayesianRidge().fit(*xy)
                self._print_multi_field_weights(y_field, xy[0], model.coef_, min_weight)

    def _ard(self):
        config = self.config['ard']
        if config['enabled']:
            min_weight = config['min_weight'] if config['min_weight'] else 0
            self._log(f'\nARD weights with magnitude ≥ {min_weight}:')
            for y_field in self.multi_y_fields:
                xy = self._multi_xy(y_field)
                if xy is None:
                    continue
                model = ARDRegression().fit(*xy)
                self._print_multi_field_weights(y_field, xy[0], model.coef_, min_weight)

    def _print_multi_field_weights(self, field: Field, x: DataFrame, weights: np.ndarray, min_weight: float = 0):
        weights_by_key = dict(zip(x.columns, weights))
        field_weights = [(x_field, weights_by_key[x_field.key]) for x_field in self.multi_x_fields
                         if x_field.key in weights_by_key]
        field_weights = [(x_field, weight) for x_field, weight in field_weights
                         if (abs(weight) >= min_weight if min_weight else weight != 0)]
        if field_weights:
            notes = [f'N={len(x)}'] if len(x) != len(self.df) else []
            dropped = [x_field.display_name for x_field in self.multi_x_fields if x_field.key not in weights_by_key]
            if dropped:
                notes.append(f'dropped {', '.join(dropped)}')
            notes_str = f' ({', '.join(notes)})' if notes else ''
            self._log(f'- {field.display_name}{notes_str}:')
            self._print_field_weights(field_weights, prefix=' -- ')

    def _plot_filename(self, y_field: Field, x_field: Field, tags: list[str] | None = None):
        # value field keys may include characters that aren't valid in filenames, e.g. '*'
        y_field_name = re.sub(r'[ <>:"/\\|?*]', '_', y_field.key.lower())
        x_field_name = re.sub(r'[ <>:"/\\|?*]', '_', x_field.key.lower())
        return f'{y_field_name}_{x_field_name}_{self._base_filename(tags)}.png'

    def _log_filename(self):
        return f'results_{self._base_filename()}.txt'

    def _base_filename(self, extra_tags: list[str] | None = None) -> str:
        tags = self.tags[:]
        if extra_tags:
            tags.extend(extra_tags)
        tags.append(str(self.df['Date'].max()))
        return '_'.join(tags)

    @staticmethod
    def _get_correlation_string(r: float) -> str:
        magnitude = abs(r)
        if magnitude >= 0.8:
            s = 'very strong'
        elif magnitude >= 0.6:
            s = 'strong'
        elif magnitude >= 0.4:
            s = 'moderate'
        elif magnitude >= 0.2:
            s = 'weak'
        else:
            s = 'very weak'
        return f'{r:.3f} ({s})'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', default=default_config_file,
                        help=f'Configuration file (default {default_config_file})')
    args = parser.parse_args()
    try:
        Regression(args.config).run()
    except FileNotFoundError as e:
        print(f'{e.filename} not found')
        sys.exit(1)
