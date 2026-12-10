"""
Linh-An Tran
CSE 163 AD
Answers the three research questions. For each food category and nutrient
it compares the median sugar or salt per 100 g of two groups of foods with
a permutation test and a bootstrap 95% confidence interval, and corrects
the p-values for running many tests (Holm). It runs three comparisons
(packaged OFF vs. generic TempoLife, packaged OFF vs. packaged TempoLife,
and packaged vs. generic within TempoLife) and repeats the main one under
several data choices to check that the answers do not depend on them.
Results go to results/test_results.csv and figures/.
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats

import data_processing as dp
import eda

RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'
N_RESAMPLES = 9999
MAX_SAMPLE = 5000
SEED = 163
ALPHA = 0.05
SALT_CAP = 25.0
# Salt above SALT_CAP g per 100 g is only realistic in these categories
# (stock cubes, soy sauce, table salt); elsewhere it is an entry error.
SALTY_CATEGORIES = ['Sauces & condiments', 'Soups']
# Names of dry concentrates that are diluted before eating (English and the
# most common French, German, and Spanish words in OFF product names).
CONCENTRATE_PATTERN = (r'\b(?:bouillon|cubes?|gravy|powder|powdered|poudre|'
                       r'pulver|polvo|tablets?|dehydrated|dry mix|soup mix|'
                       r'sauce mix)\b')
PACKAGED_OFF = 'Packaged (Open Food Facts)'
PACKAGED_TL = 'Packaged (TempoLife)'
GENERIC_TL = 'Generic (TempoLife)'
# Each comparison: name -> (group A, group B). Differences are A minus B.
COMPARISONS = {
    'Main: packaged OFF vs. generic TempoLife': (PACKAGED_OFF, GENERIC_TL),
    'Source check: packaged OFF vs. packaged TempoLife':
        (PACKAGED_OFF, PACKAGED_TL),
    'Within TempoLife: packaged vs. generic': (PACKAGED_TL, GENERIC_TL),
}
MAIN = 'Main: packaged OFF vs. generic TempoLife'
PRIMARY = 'One product per name (primary)'
VARIANT_ORDER = [PRIMARY, 'All comparison rows', 'No dry concentrates',
                 'Implausible salt removed']


def build_combined(off: pd.DataFrame, tempolife: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the labelled OFF and TempoLife DataFrames and returns their
    comparison rows stacked together, with a 'comparison' column naming
    each food's group and dataset (e.g. 'Generic (TempoLife)').
    """
    combined = pd.concat([dp.analysis_rows(off), dp.analysis_rows(tempolife)],
                         ignore_index=True)
    combined['comparison'] = eda.comparison_label(combined)
    return combined


def one_per_name(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a DataFrame of foods and returns a copy keeping only the first
    food for each dataset, category, name, and brand, so that the same
    product listed several times (different sizes, countries, or salted
    and unsalted versions) counts once.
    """
    key = ['dataset', 'food_category', 'name', 'brand']
    return df.drop_duplicates(subset=key).reset_index(drop=True)


def drop_concentrates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a DataFrame of foods and returns a copy without dry concentrates
    (stock cubes, gravy and soup mixes, powders, tablets), whose sugar and
    salt per 100 g are much higher than in the food as eaten. Foods with no
    name are kept.
    """
    names = df['name'].fillna('')
    is_concentrate = names.str.contains(CONCENTRATE_PATTERN, case=False,
                                        regex=True)
    return df[~is_concentrate].reset_index(drop=True)


def remove_implausible_salt(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a DataFrame of foods and returns a copy in which salt above
    SALT_CAP g per 100 g is set to missing, except in SALTY_CATEGORIES,
    where such values can be real. Sugar is unchanged.
    """
    result = df.copy()
    too_salty = result['salt'] > SALT_CAP
    allowed = result['food_category'].isin(SALTY_CATEGORIES)
    result['salt'] = result['salt'].mask(too_salty & ~allowed)
    return result


def make_variants(combined: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Takes the combined comparison rows and returns a dictionary from each
    data choice in VARIANT_ORDER to the matching DataFrame. Every choice
    except 'All comparison rows' starts from one product per name.
    """
    primary = one_per_name(combined)
    return {
        PRIMARY: primary,
        'All comparison rows': combined,
        'No dry concentrates': drop_concentrates(primary),
        'Implausible salt removed': remove_implausible_salt(primary),
    }


def limit_group_size(df: pd.DataFrame, max_size: int = MAX_SAMPLE,
                     seed: int = SEED) -> pd.DataFrame:
    """
    Takes a DataFrame of foods and returns a random sample with at most
    max_size foods for each food category and comparison group (smaller
    groups are kept whole). The same seed always gives the same sample.
    """
    shuffled = df.sample(frac=1, random_state=seed)
    return shuffled.groupby(['food_category', 'comparison']).head(max_size)


def median_difference(sample_a: np.ndarray, sample_b: np.ndarray,
                      axis: int = -1) -> np.ndarray:
    """
    Takes two arrays of values and returns the median of the first minus
    the median of the second, along the given axis.
    """
    return np.median(sample_a, axis=axis) - np.median(sample_b, axis=axis)


def compare_groups(sample_a: np.ndarray, sample_b: np.ndarray,
                   seed: int = SEED,
                   n_resamples: int = N_RESAMPLES) -> dict[str, float]:
    """
    Takes two arrays of values and returns a dictionary with the difference
    in medians (A minus B, 'difference'), the two-sided permutation test
    p-value ('p_value'), and the bootstrap 95% percentile confidence
    interval for the difference ('ci_low', 'ci_high'). Uses n_resamples
    shuffles and resamples; the same seed always gives the same answer.
    """
    permutation = stats.permutation_test(
        (sample_a, sample_b), median_difference, vectorized=True,
        n_resamples=n_resamples, alternative='two-sided', batch=500,
        rng=np.random.default_rng(seed))
    bootstrap = stats.bootstrap(
        (sample_a, sample_b), median_difference, vectorized=True,
        n_resamples=n_resamples, method='percentile', batch=500,
        rng=np.random.default_rng(seed))
    interval = bootstrap.confidence_interval
    return {'difference': float(median_difference(sample_a, sample_b)),
            'p_value': float(permutation.pvalue),
            'ci_low': float(interval.low), 'ci_high': float(interval.high)}


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """
    Takes a Series of p-values from one family of tests and returns the
    Holm-adjusted p-values (same index), capped at 1. A test is significant
    at level ALPHA after correction if its adjusted p-value is below ALPHA.
    """
    ordered = p_values.sort_values()
    multipliers = np.arange(len(ordered), 0, -1)
    adjusted = (ordered * multipliers).cummax().clip(upper=1)
    return adjusted.reindex(p_values.index)


def run_comparison(df: pd.DataFrame, group_a: str, group_b: str,
                   min_size: int = eda.MIN_GROUP_SIZE,
                   max_size: int = MAX_SAMPLE,
                   n_resamples: int = N_RESAMPLES) -> pd.DataFrame:
    """
    Takes combined comparison rows and the names of two comparison groups
    and tests sugar and salt in every food category where both groups have
    at least min_size foods with a value. Groups larger than max_size are
    randomly sampled down first. Returns one row per category and nutrient
    with the group sizes ('n_a', 'n_b'), medians, difference, confidence
    interval, p-value, Holm-adjusted p-value ('p_holm', adjusted across all
    rows returned), whether that p-value is significant ('significant'),
    and whether the difference is clear ('clear': significant and a
    confidence interval that excludes 0). Returns an empty DataFrame if no
    category qualifies.
    """
    in_groups = df[df['comparison'].isin([group_a, group_b])]
    sampled = limit_group_size(in_groups, max_size)
    rows = []
    for nutrient in ['sugar', 'salt']:
        with_value = sampled.dropna(subset=[nutrient])
        sizes = pd.crosstab(with_value['food_category'],
                            with_value['comparison'])
        if group_a not in sizes or group_b not in sizes:
            continue
        enough = (sizes[group_a] >= min_size) & (sizes[group_b] >= min_size)
        for category in sizes.index[enough]:
            in_category = with_value[with_value['food_category'] == category]
            values = in_category.groupby('comparison')[nutrient]
            sample_a = values.get_group(group_a).to_numpy()
            sample_b = values.get_group(group_b).to_numpy()
            result = compare_groups(sample_a, sample_b,
                                    n_resamples=n_resamples)
            result.update({'nutrient': nutrient, 'food_category': category,
                           'n_a': len(sample_a), 'n_b': len(sample_b),
                           'median_a': float(np.median(sample_a)),
                           'median_b': float(np.median(sample_b))})
            rows.append(result)
    results = pd.DataFrame(rows)
    if results.empty:
        return results
    results['p_holm'] = holm_adjust(results['p_value'])
    results['significant'] = results['p_holm'] < ALPHA
    excludes_zero = (results['ci_low'] > 0) | (results['ci_high'] < 0)
    results['clear'] = results['significant'] & excludes_zero
    return results


def run_all(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the combined comparison rows and returns the results of every
    comparison in COMPARISONS on the primary data, plus the main comparison
    under every other data choice, labelled by 'comparison' and 'variant'.
    Holm corrections are applied separately within each comparison and
    data choice.
    """
    variants = make_variants(combined)
    tables = []
    for variant in VARIANT_ORDER:
        names = COMPARISONS if variant == PRIMARY else [MAIN]
        for name in names:
            group_a, group_b = COMPARISONS[name]
            table = run_comparison(variants[variant], group_a, group_b)
            table['comparison'] = name
            table['variant'] = variant
            tables.append(table)
    columns = ['comparison', 'variant', 'nutrient', 'food_category', 'n_a',
               'n_b', 'median_a', 'median_b', 'difference', 'ci_low',
               'ci_high', 'p_value', 'p_holm', 'significant', 'clear']
    return pd.concat(tables, ignore_index=True)[columns]


def direction_label(results: pd.DataFrame) -> pd.Series:
    """
    Takes test results and returns, for each row, 'Group A higher' or
    'Group A lower' when the difference is clear (significant after
    correction and a confidence interval excluding 0), and 'No clear
    difference' otherwise.
    """
    labels = np.select(
        [results['clear'] & (results['difference'] > 0),
         results['clear'] & (results['difference'] < 0)],
        ['Group A higher', 'Group A lower'], default='No clear difference')
    return pd.Series(labels, index=results.index)


def plot_forest(results: pd.DataFrame, color_column: str, title: str,
                name: str, colors: dict[str, str],
                side_by_side: bool = False) -> None:
    """
    Takes test results and saves a forest plot: one panel per nutrient,
    one row per food category, a dot at the difference in medians with a
    line for its 95% confidence interval, colored by color_column, and a
    dashed line at no difference. If side_by_side is True, dots of
    different colors in the same row are spread out so they do not
    overlap.
    """
    plot_data = results.assign(
        err_plus=results['ci_high'] - results['difference'],
        err_minus=results['difference'] - results['ci_low'],
        nutrient=results['nutrient'].str.capitalize())
    categories_in_data = set(plot_data['food_category'])
    order = [c for c in reversed(eda.CATEGORY_ORDER)
             if c in categories_in_data]
    fig = px.scatter(plot_data, x='difference', y='food_category',
                     color=color_column, facet_col='nutrient',
                     error_x='err_plus', error_x_minus='err_minus',
                     color_discrete_map=colors, title=title,
                     category_orders={'food_category': order,
                                      'nutrient': ['Sugar', 'Salt'],
                                      color_column: list(colors)},
                     hover_data=['n_a', 'n_b', 'median_a', 'median_b',
                                 'p_holm'],
                     labels={'difference': 'Difference in medians '
                             '(g per 100 g)', 'food_category': '',
                             color_column: ''})
    fig.update_xaxes(matches=None)
    fig.add_vline(x=0, line_dash='dash', line_color='gray')
    fig.for_each_annotation(lambda a: a.update(text=a.text.split('=')[-1]))
    fig.update_traces(marker={'size': 9})
    row_height = 45
    if side_by_side:
        fig.update_traces(orientation='h')
        fig.update_layout(scattermode='group', scattergap=0.4)
        row_height = 18 * len(colors) + 24
    fig.update_layout(template='simple_white', width=1000,
                      height=230 + row_height * len(order),
                      margin={'b': 150},
                      legend={'orientation': 'h', 'yref': 'container',
                              'y': 0.02, 'yanchor': 'bottom'})
    eda.save_figure(fig, name)


def make_figures(results: pd.DataFrame) -> None:
    """
    Takes all test results and saves the three result figures: the main
    comparison, the three comparisons side by side, and the main
    comparison under each data choice.
    """
    primary = results[results['variant'] == PRIMARY]
    main = primary[primary['comparison'] == MAIN]
    main = main.assign(result=direction_label(main).replace({
        'Group A higher': 'Packaged higher',
        'Group A lower': 'Packaged lower'}))
    plot_forest(main, 'result', 'Packaged (OFF) minus generic (TempoLife): '
                'difference in median per 100 g', 'main_comparison_forest',
                {'Packaged higher': '#D55E00', 'Packaged lower': '#0072B2',
                 'No clear difference': '#999999'})
    shared = primary.groupby(['nutrient', 'food_category'])['comparison']
    in_all = primary[shared.transform('nunique') == len(COMPARISONS)]
    plot_forest(in_all, 'comparison', 'The three comparisons in categories '
                'where all are possible', 'source_check_forest',
                dict(zip(COMPARISONS, ['#D55E00', '#E69F00', '#0072B2'])),
                side_by_side=True)
    sensitivity = results[results['comparison'] == MAIN]
    plot_forest(sensitivity, 'variant', 'Main comparison under different '
                'data choices', 'sensitivity_forest',
                dict(zip(VARIANT_ORDER, ['#000000', '#56B4E9', '#009E73',
                                         '#CC79A7'])), side_by_side=True)


def summarize(results: pd.DataFrame) -> str:
    """
    Takes all test results and returns a readable text report: every
    result table, then a count of how many tests in each comparison and
    data choice were significant and in which direction.
    """
    shown = results.round({'median_a': 3, 'median_b': 3, 'difference': 3,
                           'ci_low': 3, 'ci_high': 3, 'p_value': 4,
                           'p_holm': 4})
    parts = []
    for (name, variant), table in shown.groupby(['comparison', 'variant'],
                                                sort=False):
        group_a, group_b = COMPARISONS[name]
        parts += ['=' * 70, f'{name} | {variant}',
                  f'A = {group_a}, B = {group_b}; difference = A - B', '',
                  table.drop(columns=['comparison', 'variant'])
                  .to_string(index=False), '']
    counts = pd.crosstab([results['comparison'], results['variant'],
                          results['nutrient']], direction_label(results))
    parts += ['=' * 70, 'Clear differences (Holm-adjusted p < 0.05 and '
              '95% CI excluding 0):',
              counts.to_string()]
    return '\n'.join(parts)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    off = dp.load_off(dp.OFF_FILTERED_PATH)
    tempolife = dp.load_tempolife(dp.TEMPOLIFE_PATH)
    results = run_all(build_combined(off, tempolife))
    results.to_csv(os.path.join(RESULTS_DIR, 'test_results.csv'),
                   index=False)
    make_figures(results)
    report = summarize(results)
    with open(os.path.join(RESULTS_DIR, 'test_summary.txt'), 'w') as f:
        f.write(report)
    print(report)


if __name__ == '__main__':
    main()
