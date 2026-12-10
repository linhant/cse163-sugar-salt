"""
Linh-An Tran
CSE 163 AD
Tests for analysis.py. Uses small hand-made DataFrames and arrays whose
answers can be worked out by hand, plus the sample files in test_data/.
The statistical tests use fewer resamples than the real analysis so the
tests run quickly.
"""
import os

import numpy as np
import pandas as pd

import analysis as an
import data_processing as dp
from cse163_utils import assert_equals

TEMPOLIFE_SAMPLE = 'test_data/tempolife_sample.csv'
OFF_SAMPLE = 'test_data/off_sample.tsv.gz'
OFF_SAMPLE_FILTERED = 'test_data/off_sample_filtered_analysis.csv'
FEW_RESAMPLES = 999


def make_foods() -> pd.DataFrame:
    """
    Returns a small DataFrame of combined comparison rows for the tests.
    """
    return pd.DataFrame({
        'dataset': ['Open Food Facts'] * 4 + ['TempoLife'] * 3,
        'food_category': ['Soups', 'Soups', 'Soups', 'Breads & bakery',
                          'Soups', 'Breads & bakery', 'Soups'],
        'name': ['Tomato soup', 'Tomato soup', 'Chicken bouillon cubes',
                 'White bread', 'Soup, tomato', 'Bread, white',
                 'Soup, onion, dry mix'],
        'brand': ['Acme', 'Acme', 'Acme', 'Bakery', np.nan, np.nan, np.nan],
        'comparison': [an.PACKAGED_OFF] * 4 + [an.GENERIC_TL] * 3,
        'sugar': [4.0, 4.0, 1.0, 5.0, 3.0, 4.5, 10.0],
        'salt': [0.8, 0.9, 60.0, 30.0, 0.7, 1.1, 40.0],
    })


def test_one_per_name() -> None:
    """
    Tests one_per_name: the second 'Tomato soup' by Acme is dropped even
    though its salt differs.
    """
    result = an.one_per_name(make_foods())
    assert_equals(6, len(result))
    assert_equals(0.8, result.loc[0, 'salt'])
    assert_equals(1, int((result['name'] == 'Tomato soup').sum()))


def test_drop_concentrates() -> None:
    """
    Tests drop_concentrates on English names and on OFF-style names in
    other languages; foods with no name are kept.
    """
    result = an.drop_concentrates(make_foods())
    assert_equals(['Tomato soup', 'Tomato soup', 'White bread',
                   'Soup, tomato', 'Bread, white'], result['name'].tolist())
    others = pd.DataFrame({'name': ['Bouillon de légumes', 'Cacao en poudre',
                                    'Brühe Pulver', 'Pasta, dry',
                                    'Cubed ham', np.nan]})
    # 'Cubed' is not the word 'cube', and dry pasta is sold as eaten
    assert_equals(['Pasta, dry', 'Cubed ham', np.nan],
                  an.drop_concentrates(others)['name'].tolist())


def test_remove_implausible_salt() -> None:
    """
    Tests remove_implausible_salt: 30 g salt in bread becomes missing, but
    high salt in soups is kept, sugar is untouched, and the input is not
    modified.
    """
    foods = make_foods()
    result = an.remove_implausible_salt(foods)
    assert_equals(True, bool(np.isnan(result.loc[3, 'salt'])))
    assert_equals(60.0, result.loc[2, 'salt'])
    assert_equals(40.0, result.loc[6, 'salt'])
    assert_equals(foods['sugar'], result['sugar'])
    assert_equals(30.0, foods.loc[3, 'salt'])


def test_make_variants() -> None:
    """
    Tests make_variants: one DataFrame per data choice, with the expected
    number of rows.
    """
    variants = an.make_variants(make_foods())
    assert_equals(an.VARIANT_ORDER, list(variants))
    assert_equals(6, len(variants[an.PRIMARY]))
    assert_equals(7, len(variants['All comparison rows']))
    assert_equals(4, len(variants['No dry concentrates']))
    assert_equals(6, len(variants['Implausible salt removed']))


def test_limit_group_size() -> None:
    """
    Tests limit_group_size: each category and group keeps at most the
    maximum, small groups are kept whole, and the same seed gives the
    same sample.
    """
    foods = make_foods()
    limited = an.limit_group_size(foods, max_size=1)
    sizes = limited.groupby(['food_category', 'comparison']).size()
    assert_equals([1, 1, 1, 1], sizes.tolist())
    assert_equals(7, len(an.limit_group_size(foods, max_size=10)))
    again = an.limit_group_size(foods, max_size=1)
    assert_equals(limited.index.tolist(), again.index.tolist())


def test_median_difference() -> None:
    """
    Tests median_difference on 1-D arrays and along the last axis of 2-D
    arrays (as the vectorized tests use it).
    """
    # medians are 3 and 1.5
    assert_equals(1.5, float(an.median_difference(np.array([1, 3, 5]),
                                                  np.array([0, 1, 2, 3]))))
    rows_a = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]])
    rows_b = np.array([[0.0, 0.0, 0.0], [4.0, 5.0, 6.0]])
    assert_equals([2.0, 5.0], an.median_difference(rows_a, rows_b).tolist())


def test_compare_groups() -> None:
    """
    Tests compare_groups: clearly separated groups give the smallest
    possible p-value and an interval around the true difference; identical
    groups give a large p-value; the same seed gives the same answer.
    """
    low = np.arange(0.0, 40.0)
    high = low + 100
    separated = an.compare_groups(high, low, n_resamples=FEW_RESAMPLES)
    assert_equals(100.0, separated['difference'])
    # smallest possible two-sided p-value is 2 / (resamples + 1)
    assert_equals(2 / (FEW_RESAMPLES + 1), separated['p_value'])
    assert_equals(True, separated['ci_low'] <= 100 <= separated['ci_high'])
    same = an.compare_groups(low, low.copy(), n_resamples=FEW_RESAMPLES)
    assert_equals(0.0, same['difference'])
    assert_equals(True, same['p_value'] > 0.5)
    assert_equals(same, an.compare_groups(low, low.copy(),
                                          n_resamples=FEW_RESAMPLES))


def test_holm_adjust() -> None:
    """
    Tests holm_adjust against a hand-worked example and the cap at 1.
    """
    p_values = pd.Series([0.01, 0.04, 0.03, 0.005], index=list('abcd'))
    # sorted: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04,
    # then each is raised to the largest value before it (0.04 -> 0.06)
    expected = pd.Series([0.03, 0.06, 0.06, 0.02], index=list('abcd'))
    assert_equals(expected, an.holm_adjust(p_values))
    assert_equals([1.0, 1.0], an.holm_adjust(pd.Series([0.6, 0.7])).tolist())
    assert_equals([0.2], an.holm_adjust(pd.Series([0.2])).tolist())


def make_test_groups() -> pd.DataFrame:
    """
    Returns comparison rows for testing run_comparison: in Soups, packaged
    sugar is far higher than generic; in Dairy the two groups are the
    same; Breads & bakery has too few generic foods to test.
    """
    base = np.arange(0.0, 30.0)
    parts = [
        pd.DataFrame({'food_category': 'Soups', 'comparison': an.PACKAGED_OFF,
                      'sugar': base + 50, 'salt': base}),
        pd.DataFrame({'food_category': 'Soups', 'comparison': an.GENERIC_TL,
                      'sugar': base, 'salt': base}),
        pd.DataFrame({'food_category': 'Dairy', 'comparison': an.PACKAGED_OFF,
                      'sugar': base, 'salt': base}),
        pd.DataFrame({'food_category': 'Dairy', 'comparison': an.GENERIC_TL,
                      'sugar': base, 'salt': base}),
        pd.DataFrame({'food_category': 'Breads & bakery',
                      'comparison': [an.PACKAGED_OFF] * 30 +
                      [an.GENERIC_TL] * 5,
                      'sugar': np.arange(35.0), 'salt': np.arange(35.0)}),
    ]
    return pd.concat(parts, ignore_index=True)


def test_run_comparison() -> None:
    """
    Tests run_comparison: only categories with enough foods are tested,
    the clear difference is found, the equal groups are not, and groups
    with no qualifying category give an empty result.
    """
    results = an.run_comparison(make_test_groups(), an.PACKAGED_OFF,
                                an.GENERIC_TL, n_resamples=FEW_RESAMPLES)
    assert_equals(4, len(results))
    assert_equals(['Dairy', 'Soups'],
                  sorted(results['food_category'].unique()))
    soups_sugar = results[(results['food_category'] == 'Soups') &
                          (results['nutrient'] == 'sugar')].iloc[0]
    assert_equals(50.0, soups_sugar['difference'])
    assert_equals([30, 30], [soups_sugar['n_a'], soups_sugar['n_b']])
    assert_equals(True, bool(soups_sugar['clear']))
    dairy = results[results['food_category'] == 'Dairy']
    assert_equals([False, False], dairy['clear'].tolist())
    assert_equals(0, len(an.run_comparison(make_test_groups(),
                                           an.PACKAGED_OFF, an.PACKAGED_TL,
                                           n_resamples=FEW_RESAMPLES)))


def test_direction_label() -> None:
    """
    Tests direction_label: a significant result whose interval includes 0
    is not a clear difference.
    """
    results = pd.DataFrame({'difference': [2.0, -1.0, 3.0, -0.5],
                            'clear': [True, True, False, False]})
    assert_equals(['Group A higher', 'Group A lower', 'No clear difference',
                   'No clear difference'],
                  an.direction_label(results).tolist())


def test_build_combined() -> None:
    """
    Tests build_combined on the sample files.
    """
    dp.filter_off(OFF_SAMPLE, OFF_SAMPLE_FILTERED)
    combined = an.build_combined(dp.load_off(OFF_SAMPLE_FILTERED),
                                 dp.load_tempolife(TEMPOLIFE_SAMPLE))
    # 5 branded OFF products + 4 TempoLife comparison rows
    assert_equals(9, len(combined))
    assert_equals({an.PACKAGED_OFF: 5, an.GENERIC_TL: 3, an.PACKAGED_TL: 1},
                  combined['comparison'].value_counts().to_dict())


def main():
    test_one_per_name()
    test_drop_concentrates()
    test_remove_implausible_salt()
    test_make_variants()
    test_limit_group_size()
    test_median_difference()
    test_compare_groups()
    test_holm_adjust()
    test_run_comparison()
    test_direction_label()
    test_build_combined()
    os.remove(OFF_SAMPLE_FILTERED)
    print('All analysis tests passed!')


if __name__ == '__main__':
    main()
