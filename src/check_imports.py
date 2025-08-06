# check_imports.py
import sys
sys.path.insert(0, 'src')
import importlib

modules_to_check = [
    'clustering',
    'llm_cluster_trend_analysis', 
    'performance',
    'enrich_trend_summaries',
    'llm_generate_ads',
    'llm_utils',
    'merge_performance_metrics'
]

print("Checking available functions in each module:\n")

for module_name in modules_to_check:
    print(f"\n{module_name}.py:")
    print("-" * 40)
    try:
        module = importlib.import_module(module_name)
        functions = [item for item in dir(module) if not item.startswith('_') and callable(getattr(module, item))]
        for func in functions:
            print(f"  - {func}")
    except ImportError as e:
        print(f"  ERROR: Could not import - {e}")
    except Exception as e:
        print(f"  ERROR: {e}")