"""Register the module-aware BERTopic kernel for COSMOS Desktop."""

import json
from pathlib import Path


def main():
    code_folder = Path(__file__).resolve().parent
    launcher = code_folder / 'launch_cosmos_bertopic_kernel.sh'
    python = code_folder / '.venv-bertopic' / 'bin' / 'python'
    if not launcher.is_file():
        raise FileNotFoundError(f'Missing kernel launcher: {launcher}')
    if not python.is_file():
        raise FileNotFoundError(f'Missing virtual environment Python: {python}')

    kernel_folder = Path.home() / '.local/share/jupyter/kernels/full-post-bertopic'
    kernel_folder.mkdir(parents=True, exist_ok=True)
    specification = {
        'argv': ['/bin/bash', str(launcher), '-f', '{connection_file}'],
        'display_name': 'Python 3.11 (full-post BERTopic)',
        'language': 'python',
        'env': {'JUPYTER_PREFER_ENV_PATH': '0'},
    }
    kernel_path = kernel_folder / 'kernel.json'
    kernel_path.write_text(json.dumps(specification, indent=2) + '\n', encoding='utf-8')
    print(f'Registered module-aware BERTopic kernel: {kernel_path}')
    print(f'Kernel launcher: {launcher}')


if __name__ == '__main__':
    main()
