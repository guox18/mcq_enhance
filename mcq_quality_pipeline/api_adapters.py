"""API adapters for different LLM backends."""

import os
import json
import requests
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


class LLMAdapter(ABC):
    """Abstract base class for LLM API adapters."""
    
    def __init__(self, model: str, temperature: float = 0.1, **kwargs):
        self.model = model
        self.temperature = temperature
        self.kwargs = kwargs
    
    @abstractmethod
    def call(self, messages: list, **kwargs) -> Optional[str]:
        """Call the LLM API and return response text."""
        pass


class OpenAIAdapter(LLMAdapter):
    """OpenAI API adapter."""
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1, **kwargs):
        super().__init__(model, temperature, **kwargs)
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable not found")
    
    def call(self, messages: list, **kwargs) -> Optional[str]:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key)
            
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=kwargs.get('max_tokens', 1000),
                **self.kwargs
            )
            
            return response.choices[0].message.content
            
        except ImportError:
            print("❌ OpenAI library not installed. Please install: pip install openai")
            return None
        except Exception as e:
            print(f"❌ OpenAI API error: {e}")
            return None


class GeminiAdapter(LLMAdapter):
    """Google Gemini API adapter."""
    
    def __init__(self, model: str = "gemini-1.5-flash", temperature: float = 0.1, **kwargs):
        super().__init__(model, temperature, **kwargs)
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable not found")
    
    def call(self, messages: list, **kwargs) -> Optional[str]:
        try:
            # Try using google-generativeai library first
            import google.generativeai as genai
            
            genai.configure(api_key=self.api_key)
            model_instance = genai.GenerativeModel(self.model)
            
            # Convert messages to simple text prompt
            prompt = self._convert_messages_to_prompt(messages)
            
            response = model_instance.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=self.temperature,
                    max_output_tokens=kwargs.get('max_tokens', 1000),
                )
            )
            
            return response.text
            
        except ImportError:
            # Fallback to direct HTTP API
            return self._call_direct_api(messages, **kwargs)
        except Exception as e:
            print(f"❌ Gemini API error: {e}")
            return None
    
    def _call_direct_api(self, messages: list, **kwargs) -> Optional[str]:
        """Direct HTTP API call for Gemini."""
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            
            prompt = self._convert_messages_to_prompt(messages)
            
            data = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": self.temperature,
                    "maxOutputTokens": kwargs.get('max_tokens', 1000),
                }
            }
            
            params = {"key": self.api_key}
            proxies = {'http': None, 'https': None}
            
            response = requests.post(
                url, 
                json=data, 
                params=params,
                proxies=proxies,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                if 'candidates' in result and len(result['candidates']) > 0:
                    return result['candidates'][0]['content']['parts'][0]['text']
            else:
                print(f"❌ Gemini API HTTP error {response.status_code}: {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Gemini direct API error: {e}")
            return None
    
    def _convert_messages_to_prompt(self, messages: list) -> str:
        """Convert OpenAI-style messages to simple prompt."""
        prompt_parts = []
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            if role == 'system':
                prompt_parts.append(f"System: {content}")
            elif role == 'user':
                prompt_parts.append(f"User: {content}")
            elif role == 'assistant':
                prompt_parts.append(f"Assistant: {content}")
            else:
                prompt_parts.append(content)
        return "\n\n".join(prompt_parts)


class CustomAPIAdapter(LLMAdapter):
    """Adapter for custom API endpoints (OpenAI-compatible)."""
    
    def __init__(self, model: str = "qwen", temperature: float = 0.1, 
                 base_url: str = "http://10.130.129.48:8000/v1", 
                 api_key: str = "custom-key", **kwargs):
        super().__init__(model, temperature, **kwargs)
        self.base_url = base_url
        self.api_key = api_key or os.getenv("CUSTOM_API_KEY", "custom-key")
    
    def call(self, messages: list, **kwargs) -> Optional[str]:
        # Try OpenAI client with custom endpoint first
        openai_result = self._try_openai_client(messages, **kwargs)
        if openai_result:
            return openai_result
        
        # Fallback to direct HTTP
        return self._call_direct_http(messages, **kwargs)
    
    def _try_openai_client(self, messages: list, **kwargs) -> Optional[str]:
        """Try using OpenAI client with custom base URL."""
        try:
            from openai import OpenAI
            
            client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key
            )
            
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=kwargs.get('max_tokens', 1000),
                **self.kwargs
            )
            
            return response.choices[0].message.content
            
        except ImportError:
            print("⚠️  OpenAI library not available, using direct HTTP")
            return None
        except Exception as e:
            print(f"⚠️  OpenAI client failed: {e}, trying direct HTTP")
            return None
    
    def _call_direct_http(self, messages: list, **kwargs) -> Optional[str]:
        """Direct HTTP call to custom API."""
        try:
            url = f"{self.base_url}/chat/completions"
            
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            data = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": kwargs.get('max_tokens', 1000),
                **self.kwargs
            }
            
            response = requests.post(url, headers=headers, json=data, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                if 'choices' in result and len(result['choices']) > 0:
                    return result['choices'][0]['message']['content']
            else:
                print(f"❌ Custom API HTTP error {response.status_code}: {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Custom API direct HTTP error: {e}")
            return None


class LLMFactory:
    """Factory for creating LLM adapters."""
    
    @staticmethod
    def create_adapter(provider: str, **config) -> LLMAdapter:
        """Create appropriate LLM adapter based on provider."""
        provider = provider.lower()
        
        if provider == "openai":
            return OpenAIAdapter(**config)
        elif provider == "gemini":
            return GeminiAdapter(**config)
        elif provider == "custom":
            return CustomAPIAdapter(**config)
        else:
            raise ValueError(f"Unsupported provider: {provider}. Choose from: openai, gemini, custom")
    
    @staticmethod
    def create_from_config(config: Dict[str, Any]) -> LLMAdapter:
        """Create adapter from configuration dictionary."""
        provider = config.get("provider", "custom")
        # Remove provider from config to avoid duplicate argument
        adapter_config = {k: v for k, v in config.items() if k != "provider"}
        return LLMFactory.create_adapter(provider, **adapter_config)


def test_all_adapters():
    """Test all available adapters."""
    test_messages = [
        {"role": "user", "content": "请回答：1+1等于多少？只需要回答数字。"}
    ]
    
    # Test configurations
    configs = [
        {
            "name": "Custom API",
            "provider": "custom",
            "model": "qwen",
            "base_url": "http://10.130.129.48:8000/v1",
            "api_key": "test-key"
        }
    ]
    
    # Add OpenAI if API key available
    if os.getenv("OPENAI_API_KEY"):
        configs.append({
            "name": "OpenAI",
            "provider": "openai",
            "model": "gpt-4o-mini"
        })
    
    # Add Gemini if API key available
    if os.getenv("GEMINI_API_KEY"):
        configs.append({
            "name": "Gemini",
            "provider": "gemini",
            "model": "gemini-1.5-flash"
        })
    
    print("🧪 Testing all available LLM adapters...")
    print("=" * 50)
    
    for config in configs:
        name = config.pop("name")
        print(f"\n🔗 Testing {name}:")
        
        try:
            adapter = LLMFactory.create_from_config(config)
            response = adapter.call(test_messages)
            
            if response:
                print(f"✅ {name} response: {response}")
            else:
                print(f"❌ {name} failed to respond")
                
        except Exception as e:
            print(f"❌ {name} error: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 Testing completed!")


if __name__ == "__main__":
    test_all_adapters()
