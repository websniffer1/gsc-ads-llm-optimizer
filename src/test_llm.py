import google.generativeai as genai
import toml
import os
import time
import anthropic # Keep anthropic for Claude fallback

# --- Configuration Loading ---
config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'connections.toml')
print(f"[DEBUG] Loading config from: {config_path}")

try:
    with open(config_path, 'r') as f:
        config = toml.load(f)
except FileNotFoundError:
    print(f"[ERROR] Configuration file not found at: {config_path}")
    print("[INFO] Please ensure 'connections.toml' exists and is correctly placed.")
    exit()

# Get primary and secondary LLM providers
primary_provider = config.get('llm', {}).get('provider')
secondary_provider = config.get('llm', {}).get('provider2')

print(f"[DEBUG] Primary LLM provider: {primary_provider}")
print(f"[DEBUG] Secondary LLM provider: {secondary_provider}")

# Get API keys
claude_key = config.get('claude', {}).get('api_key')
gemini_key = config.get('gemini', {}).get('api_key2') # Using api_key2 as per your config

print(f"[DEBUG] Claude key loaded? {bool(claude_key)}")
print(f"[DEBUG] Gemini key loaded? {bool(gemini_key)}")

# --- API Call Logic with Fallback ---
providers_to_try = []
if primary_provider:
    providers_to_try.append(primary_provider)
if secondary_provider and secondary_provider != primary_provider: # Avoid trying the same provider twice
    providers_to_try.append(secondary_provider)

response_text = None
successful_provider = None

for current_provider in providers_to_try:
    print(f"\n[ATTEMPT] Trying LLM provider: {current_provider}")

    if current_provider == 'claude':
        if claude_key:
            try:
                print("[TEST] Initializing Claude client...")
                client = anthropic.Anthropic(api_key=claude_key)

                print("[TEST] Sending prompt to Claude Sonnet 4...")
                # Retry logic for handling overloaded errors (specific to Claude)
                max_retries = 3
                retry_delay = 2
                for attempt in range(max_retries):
                    try:
                        msg = client.messages.create(
                            model="claude-sonnet-4-20250514",
                            max_tokens=256,
                            messages=[{"role": "user", "content": "Say hello in one short sentence."}]
                        )
                        response_text = msg.content[0].text
                        successful_provider = 'claude'
                        print("[TEST] Raw response object:", msg)
                        print("[TEST] Response text:", response_text)
                        print("[SUCCESS] API call completed successfully with Claude!")
                        break # Exit retry loop on success
                    except anthropic.OverloadedError as e:
                        if attempt < max_retries - 1:
                            print(f"[RETRY] Claude server overloaded, waiting {retry_delay} seconds before retry {attempt + 2}/{max_retries}...")
                            time.sleep(retry_delay)
                            retry_delay *= 2
                        else:
                            print(f"[ERROR] Claude API call failed after {max_retries} attempts due to overload: {e}")
                            print("[INFO] Claude servers are currently overloaded. Attempting next provider if available.")
                            break # Exit retry loop, will try next provider
                    except Exception as e:
                        print(f"[ERROR] Claude API call failed: {e}")
                        print(f"[ERROR] Error type: {type(e).__name__}")
                        print("[INFO] Attempting next provider if available.")
                        break # Don't retry for other types of errors
                if response_text: # If we got a response, break out of the provider loop
                    break
            except Exception as e:
                print(f"[ERROR] Failed to initialize Claude client or unexpected error: {e}")
                print("[INFO] Attempting next provider if available.")
        else:
            print("[WARNING] No Claude API key found. Cannot use Claude.")

    elif current_provider == 'gemini':
        if gemini_key:
            try:
                print("[TEST] Initializing Gemini client...")
                genai.configure(api_key=gemini_key)
                model_name = "gemini-1.5-flash-latest"
                print(f"[TEST] Using Gemini model: {model_name}")

                model = genai.GenerativeModel(model_name)
                print("[TEST] Sending prompt to Gemini...")

                response = model.generate_content("Say hello in one short sentence.")
                response_text = response.text
                successful_provider = 'gemini'
                print("[TEST] Raw response object:", response)
                print("[TEST] Response text:", response_text)
                print("[SUCCESS] API call completed successfully with Gemini!")
                break # Exit provider loop on success
            except Exception as e:
                print(f"[ERROR] Gemini API call failed: {e}")
                print(f"[ERROR] Error type: {type(e).__name__}")
                print("[INFO] Please check your Gemini API key, network connection, or model availability. Attempting next provider if available.")
        else:
            print("[WARNING] No Gemini API key found. Cannot use Gemini.")
    else:
        print(f"[WARNING] Unknown LLM provider '{current_provider}' specified in connections.toml. Skipping.")

# --- Final Output ---
if response_text:
    print(f"\n[FINAL RESULT] Successfully got response from {successful_provider}: {response_text}")
else:
    print("\n[FINAL RESULT] Failed to get a response from any configured LLM provider.")
    print("[INFO] Please check your connections.toml for correct provider names and API keys.")

