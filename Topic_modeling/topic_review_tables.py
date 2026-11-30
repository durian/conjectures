"""Build readable tuning-topic tables without refitting a BERTopic model."""

from pathlib import Path

import numpy as np
import pandas as pd


def build_topic_review(assignments, topic_terms, seed=42):
    """Describe topic reach relative to the complete shared tuning sample.

    The equal-weight score is an illustrative reach index, not a cluster-quality
    or evenness measure. Missing/blank influencer and country values do not
    contribute to their respective counts or denominators.
    """
    required = {'topic_id', 'post_id', 'influencer_id', 'account_country_primary', 'original_text'}
    missing = required.difference(assignments.columns)
    if missing:
        raise ValueError(f'Tuning assignments are missing columns: {sorted(missing)}')
    if assignments['post_id'].isna().any() or assignments['post_id'].duplicated().any():
        raise ValueError('Tuning assignments must have one unique, nonmissing post_id per row.')
    required_terms = {'topic_id', 'rank', 'term'}
    if not required_terms.issubset(topic_terms.columns):
        raise ValueError('Topic terms must contain topic_id, rank and term.')

    posts = assignments.copy()
    for column in ['influencer_id', 'account_country_primary']:
        posts[column] = posts[column].astype('string').str.strip().replace('', pd.NA)
    totals = {
        'posts': len(posts),
        'influencers': int(posts['influencer_id'].nunique()),
        'countries': int(posts['account_country_primary'].nunique()),
    }
    if not totals['posts']:
        raise ValueError('The tuning assignments are empty.')
    terms = topic_terms.sort_values(['topic_id', 'rank']).groupby('topic_id')['term'].apply(
        lambda values: '; '.join(str(value) for value in values.head(10) if pd.notna(value))
    ).to_dict()

    rng = np.random.default_rng(seed)
    rows = []
    for topic_id, group in posts.groupby('topic_id', sort=True, dropna=False):
        if pd.isna(topic_id):
            raise ValueError('Each tuning assignment must have a topic_id.')
        ordered = group.sort_values('post_id', kind='stable')
        # Choose one post per known influencer first; fill any remaining slots
        # with other posts only when fewer than three influencers are available.
        shuffled = ordered.iloc[rng.permutation(len(ordered))]
        known = shuffled.dropna(subset=['influencer_id'])
        distinct_authors = known.drop_duplicates('influencer_id').head(3)
        remaining = shuffled.loc[~shuffled['post_id'].isin(distinct_authors['post_id'])]
        chosen = pd.concat([distinct_authors, remaining.head(3 - len(distinct_authors))])
        examples = chosen['original_text'].fillna('').astype(str).tolist()
        influencer_count = int(group['influencer_id'].nunique())
        author_counts = group['influencer_id'].dropna().value_counts()
        known_author_posts = int(author_counts.sum())
        exact_duplicate_posts = int(group['original_text'].fillna('').astype(str).duplicated(keep=False).sum())
        country_count = int(group['account_country_primary'].nunique())
        post_share = len(group) / totals['posts']
        influencer_share = influencer_count / totals['influencers'] if totals['influencers'] else np.nan
        country_share = country_count / totals['countries'] if totals['countries'] else np.nan
        is_outlier = int(topic_id) == -1
        shares = (post_share, influencer_share, country_share)
        score = float(np.mean(shares)) if not is_outlier and all(pd.notna(x) for x in shares) else np.nan
        row = {
            'topic_id': int(topic_id),
            'topic_status': 'outlier' if is_outlier else 'topic',
            'posts': len(group),
            'unique_influencers': influencer_count,
            'posts_with_known_influencer': known_author_posts,
            'largest_influencer_share_of_topic': float(author_counts.iloc[0] / len(group)) if len(author_counts) else np.nan,
            'top_three_influencers_share_of_topic': float(author_counts.head(3).sum() / len(group)) if len(author_counts) else np.nan,
            'posts_in_exact_duplicate_groups': exact_duplicate_posts,
            'unique_countries': country_count,
            'post_share_of_sample': post_share,
            'influencer_share_of_sample': influencer_share,
            'country_share_of_sample': country_share,
            'equal_weight_reach_index': score,
            'top_10_words': 'Unassigned outliers' if is_outlier else terms.get(topic_id, ''),
        }
        for index in range(3):
            row[f'random_post_{index + 1}'] = examples[index] if index < len(examples) else None
            row[f'random_post_{index + 1}_influencer_id'] = chosen.iloc[index]['influencer_id'] if index < len(chosen) else None
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ['topic_status', 'posts', 'topic_id'], ascending=[False, False, True], kind='stable'
    ).reset_index(drop=True), totals


def save_topic_review(folder, seed=42):
    """Read one tuning result and write its private, full-text review CSV."""
    folder = Path(folder)
    assignments = pd.read_parquet(folder / 'topic_assignments.parquet')
    terms = pd.read_parquet(folder / 'topic_terms.parquet')
    table, totals = build_topic_review(assignments, terms, seed)
    path = folder / 'topic_review.csv'
    table.to_csv(path, index=False, encoding='utf-8-sig')
    return table, totals, path
