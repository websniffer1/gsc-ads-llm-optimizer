"""
run_agentic_pipeline.py - Run the fully agentic pipeline with your existing code
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

# Add your src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))


try:
    from langgraph_pipeline_agentic import run_agentic_pipeline, Goal, compiled
    from agentic_config import PipelineConfig, check_existing_outputs
except ImportError as e:
    print(f"Import Error: {e}")
    print("\nPlease create the following files first:")
    print("   1. src/langgraph_pipeline_agentic.py - Copy from the 'Fully Agentic LangGraph Pipeline' artifact")
    print("   2. src/agentic_config.py - Copy from the 'Integration Configuration' artifact")
    print("\nThese files contain the agentic pipeline code and configuration.")
    sys.exit(1)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"output/agentic_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    ]
)
logger = logging.getLogger(__name__)


def check_prerequisites():
    """Check if required files and dependencies are available"""
    config = PipelineConfig()
    
    # Check for embeddings
    embed_path = config.get_data_path("embeddings", check_exists=True)
    if not embed_path:
        logger.error("No embeddings found! Please run generate_embeddings.py first.")
        logger.error("Expected locations:")
        logger.error(f"  - {config.data_paths['embeddings']}")
        logger.error(f"  - {config.data_paths['embeddings_alt']}")
        return False
    
    logger.info(f"Found embeddings at: {embed_path}")
    
    # Check what other outputs exist
    existing = check_existing_outputs(config)
    logger.info("Existing outputs:")
    for output, exists in existing.items():
        logger.info(f"  {output}: {'✓' if exists else '✗'}")

    # Check for vector store
    vector_store_path = Path("output/faiss_index")
    if vector_store_path.exists():
        logger.info("RAG vector store available - historical insights enabled")
    else:
        logger.info("No vector store found - RAG features disabled")
    
    return True


def run_with_reuse(goal: Goal, reuse_existing: bool = False):
    """Run pipeline with option to reuse existing outputs"""
    config = PipelineConfig()
    
    if reuse_existing:
        logger.info("Checking for existing outputs to reuse...")
        existing = check_existing_outputs(config)
        
        # Enable reuse for existing outputs
        for output, exists in existing.items():
            if exists:
                config.reuse_settings[f"use_existing_{output}"] = True
                logger.info(f"  Will reuse existing {output}")
    
    # Create initial state with config
    initial_state = {
        "goal": goal,
        "start_time": datetime.now(),
        "iteration_count": 0,
        "strategies_tried": [],
        "quality_scores": {},
        "insights": [],
        "decisions_made": [],
        "failures": [],
        "step_times": {},
        "confidence": 1.0,
        # Add reuse settings to state
        **config.reuse_settings
    }
    
    # Run the pipeline
    logger.info(f"Starting agentic pipeline with goal: {goal.value}")
    logger.info("="*60)
    
    try:
        # Invoke with increased recursion limit
        result = compiled.invoke(initial_state, config={"recursion_limit": 50})
        return result
    except Exception as e:
        logger.exception("Pipeline failed")
        raise


def interactive_mode():
    """Interactive mode to choose settings"""
    print("\nAgentic Pipeline Runner")
    print("="*40)
    
    # Check prerequisites
    if not check_prerequisites():
        print("\nPrerequisites check failed. Please generate embeddings first.")
        return
    
    # Choose goal
    print("\nAvailable goals:")
    for i, goal in enumerate(Goal, 1):
        print(f"  {i}. {goal.value}")
    
    goal_choice = input("\nSelect goal (1-5) [default: 3]: ").strip() or "3"
    try:
        goal_idx = int(goal_choice) - 1
        goal = list(Goal)[goal_idx]
    except (ValueError, IndexError):
        print("Invalid choice, using balanced_performance")
        goal = Goal.BALANCED_PERFORMANCE
    
    # Ask about reuse
    reuse = input("\nReuse existing outputs where available? (y/N): ").strip().lower() == 'y'
    
    # Confirm
    print(f"\nSettings:")
    print(f"  Goal: {goal.value}")
    print(f"  Reuse existing: {reuse}")
    
    if input("\nProceed? (Y/n): ").strip().lower() != 'n':
        print("\n" + "="*60)
        result = run_with_reuse(goal, reuse)
        
        # Print summary
        print("\n" + "="*60)
        print("Pipeline Complete!")
        print("="*60)
        
        if "insights" in result:
            print("\nKey Insights:")
            for insight in result["insights"][-5:]:  # Last 5 insights
                print(f"  • {insight}")
        
        if "quality_scores" in result:
            print("\nQuality Scores:")
            for metric, score in result["quality_scores"].items():
                print(f"  • {metric}: {score:.2%}")
        
        print(f"\nTotal execution time: {sum(result.get('step_times', {}).values()):.1f}s")
        print(f"Final confidence: {result.get('confidence', 0):.2%}")
        print(f"\nCheck output/pipeline_insights.json for detailed analysis")


def main():
    parser = argparse.ArgumentParser(
        description="Run the fully agentic pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python run_agentic_pipeline.py
  
  # Run with specific goal
  python run_agentic_pipeline.py --goal maximize_roas
  
  # Run with reuse of existing outputs
  python run_agentic_pipeline.py --goal quick_wins --reuse
  
  # Check prerequisites only
  python run_agentic_pipeline.py --check-only
        """
    )
    
    parser.add_argument(
        "--goal",
        type=str,
        choices=[g.value for g in Goal],
        help="Goal for the agent to optimize"
    )
    
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse existing outputs where available"
    )
    
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check prerequisites without running"
    )
    
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum iterations before stopping (default: 10)"
    )
    
    args = parser.parse_args()
    
    if args.check_only:
        if check_prerequisites():
            print("All prerequisites satisfied")
        else:
            print("Prerequisites check failed")
        return
    
    if args.goal:
        # Direct execution mode
        if not check_prerequisites():
            logger.error("Prerequisites check failed")
            sys.exit(1)
        
        goal = Goal(args.goal)
        result = run_with_reuse(goal, args.reuse)
        
        # Print summary
        logger.info("\n" + "="*50)
        logger.info("PIPELINE EXECUTION COMPLETE")
        logger.info("="*50)
        
        if result.get("status") == "completed":
            logger.info("Success!")
        else:
            logger.warning("Pipeline ended with status: %s", result.get("status", "unknown"))
    else:
        # Interactive mode
        interactive_mode()


if __name__ == "__main__":
    main()