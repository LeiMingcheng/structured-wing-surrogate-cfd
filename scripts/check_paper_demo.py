#!/usr/bin/env python3
'''Validate and plot one archived wing pressure section.'''
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.data) as archive, archive.open('fig06/display_eta_cp.csv') as raw:
        rows = list(csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8')))
    selected = [row for row in rows if row['sample'] == 'section-dlrf6-0079'
                and float(row['requested_eta']) == 0.5 and row['profile_plot_mask'] == 'True']
    assert len(rows) == 1440 and selected
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axis = plt.subplots(figsize=(5.2, 3.4))
    axis.spines[['top', 'right']].set_visible(False)
    for key, label, color in [('cold_cp', 'CFD', '#272727'),
                              ('raw_cp', 'FSB', '#54738b'),
                              ('warm_cp', 'FSB–NK', '#a96744')]:
        axis.plot([float(x['x_over_c']) for x in selected],
                  [float(x[key]) for x in selected], label=label, color=color, linewidth=1)
    axis.set_xlabel('Chord coordinate, x/c')
    axis.set_ylabel('Pressure coefficient, Cp')
    axis.invert_yaxis()
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    print(f'Wrote pressure curves using {len(selected)} points per method.')


if __name__ == '__main__':
    main()
