from pathlib import Path
import toml
import anthropic
import google.generativeai as genai
import time
import sys # Import sys for exiting gracefully

# --- Configuration Loading ---
# Determine the path to connections.toml relative to the current script
CONFIG_PATH = Path(__file__).resolve().parent.parent / "connections.toml"
print(f"[DEBUG] Loading config from: {CONFIG_PATH}")

# ADDED DEBUG PRINT STATEMENT HERE
print(f"[DEBUG] Attempting to open config file at: {CONFIG_PATH}")

try:
    config = toml.load(CONFIG_PATH)
except FileNotFoundError:
    print(f"[ERROR] Configuration file not found at: {CONFIG_PATH}")
    print("[INFO] Please ensure 'connections.toml' exists at the path printed above and is correctly placed.")
    sys.exit(1) # Exit the script if config file is not found

# Get primary and secondary LLM providers from [llm] section
primary_provider = config.get('llm', {}).get('provider')
secondary_provider = config.get('llm', {}).get('provider2')

print(f"[DEBUG] Primary LLM provider configured: {primary_provider}")
print(f"[DEBUG] Secondary LLM provider configured: {secondary_provider}")

# Get API keys from their respective sections
claude_key = config.get("claude", {}).get("api_key")
gemini_key = config.get("gemini", {}).get("api_key2") # Using api_key2 as per your config

print(f"[DEBUG] Claude API key loaded? {bool(claude_key)}")
print(f"[DEBUG] Gemini API key loaded? {bool(gemini_key)}")

# --- LLM Interaction Function with Fallback ---
def analyze_trends(
    prompt: str,
    claude_model: str = "claude-sonnet-4-20250514",
    gemini_model: str = "gemini-1.5-flash-latest",
    max_tokens: int = 1024
) -> str:
    """
    Sends a prompt to the configured LLM providers with fallback logic.
    Attempts the primary provider first, then the secondary if the primary fails.
    """
    providers_to_try = []
    if primary_provider:
        providers_to_try.append(primary_provider)
    # Add secondary provider only if it's different from primary and exists
    if secondary_provider and secondary_provider != primary_provider:
        providers_to_try.append(secondary_provider)

    if not providers_to_try:
        raise ValueError("No LLM providers configured in connections.toml under [llm] 'provider' or 'provider2'.")

    response_text = None
    successful_provider_name = None

    for current_provider in providers_to_try:
        print(f"\n[ATTEMPT] Trying LLM provider: {current_provider.upper()}")

        if current_provider == 'claude':
            if claude_key:
                try:
                    print("[INFO] Initializing Claude client...")
                    # Initialize client inside the loop to ensure fresh state if retrying
                    claude_client = anthropic.Anthropic(api_key=claude_key)

                    print(f"[INFO] Sending prompt to Claude model: {claude_model}...")
                    # Retry logic for handling Claude-specific errors like OverloadedError
                    max_retries = 3
                    retry_delay = 2 # Start with 2 seconds
                    for attempt in range(max_retries):
                        try:
                            msg = claude_client.messages.create(
                                model=claude_model,
                                max_tokens=max_tokens,
                                messages=[{"role": "user", "content": prompt}]
                            )
                            if hasattr(msg.content[0], 'text'):
                                response_text = msg.content[0].text.strip()
                            else:
                                response_text = str(msg.content) # Fallback for unexpected content structure
                            successful_provider_name = 'Claude'
                            print(f"[SUCCESS] API call completed successfully with {successful_provider_name}!")
                            break # Exit retry loop on success
                        except anthropic.OverloadedError as e:
                            if attempt < max_retries - 1:
                                print(f"[RETRY] Claude server overloaded, waiting {retry_delay} seconds before retry {attempt + 2}/{max_retries}...")
                                time.sleep(retry_delay)
                                retry_delay *= 2 # Exponential backoff
                            else:
                                print(f"[ERROR] Claude API call failed after {max_retries} attempts due to overload: {e}")
                                print("[INFO] Claude servers are currently overloaded. Attempting next provider if available.")
                                break # Exit retry loop, will try next provider
                        except Exception as e:
                            print(f"[ERROR] Claude API call failed: {e}")
                            print(f"[ERROR] Error type: {type(e).__name__}")
                            print("[INFO] Attempting next provider if available.")
                            break # Don't retry for other types of errors
                    if response_text: # If we got a response from Claude, break out of the provider loop
                        break
                except Exception as e:
                    print(f"[ERROR] Failed to initialize Claude client or unexpected error during Claude attempt: {e}")
                    print("[INFO] Attempting next provider if available.")
            else:
                print("[WARNING] No Claude API key found. Cannot use Claude.")

        elif current_provider == 'gemini':
            if gemini_key:
                try:
                    print("[INFO] Initializing Gemini client...")
                    genai.configure(api_key=gemini_key)
                    print(f"[INFO] Sending prompt to Gemini model: {gemini_model}...")

                    gemini_model_instance = genai.GenerativeModel(gemini_model)
                    response = gemini_model_instance.generate_content(prompt)

                    response_text = response.text.strip()
                    successful_provider_name = 'Gemini'
                    print(f"[SUCCESS] API call completed successfully with {successful_provider_name}!")
                    break # Exit provider loop on success
                except Exception as e:
                    print(f"[ERROR] Gemini API call failed: {e}")
                    print(f"[ERROR] Error type: {type(e).__name__}")
                    print("[INFO] Please check your Gemini API key, network connection, or model availability. Attempting next provider if available.")
            else:
                print("[WARNING] No Gemini API key found. Cannot use Gemini.")
        else:
            print(f"[WARNING] Unknown LLM provider '{current_provider}' specified in connections.toml. Skipping.")

    if response_text:
        print(f"\n[FINAL RESULT] Successfully obtained response from {successful_provider_name}.")
        return response_text
    else:
        raise RuntimeError("Failed to get a response from any configured LLM provider.")

# --- Example Usage (for testing) ---
if __name__ == "__main__":
    test_prompt = "What are the top 3 emerging trends in AI in one short sentence?"
    try:
        analysis_result = analyze_trends(test_prompt)
        print("\n--- Analysis Result ---")
        print(analysis_result)
    except Exception as e:
        print(f"\n[APPLICATION ERROR] An error occurred during trend analysis: {e}")

