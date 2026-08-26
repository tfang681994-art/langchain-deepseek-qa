"""LangChain 中间件 Demo - 展示 Callbacks 的常见用法"""

import time
import json
from datetime import datetime
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek import ChatDeepSeek

# ==================== 中间件实现 ====================

class LoggerMiddleware(BaseCallbackHandler):
    """日志中间件：记录每一步的输入输出"""
    
    def __init__(self):
        self.step_count = 0
    
    def on_chain_start(self, serialized, inputs, **kwargs):
        self.step_count += 1
        name = serialized.get('name', 'unknown') if serialized else 'unknown'
        print(f"\n{'='*50}")
        print(f"[Step {self.step_count}] Chain 开始: {name}")
        print(f"输入: {json.dumps(inputs, ensure_ascii=False)[:200]}")
    
    def on_chain_end(self, outputs, **kwargs):
        print(f"[Step {self.step_count}] Chain 结束")
        print(f"输出: {json.dumps(outputs, ensure_ascii=False)[:200]}")
        print(f"{'='*50}")


class TimerMiddleware(BaseCallbackHandler):
    """计时中间件：统计每个步骤耗时"""
    
    def __init__(self):
        self.timers = {}
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.timers['llm_start'] = time.time()
        print(f"\n⏱️  LLM 调用开始...")
    
    def on_llm_end(self, response, **kwargs):
        if 'llm_start' in self.timers:
            elapsed = time.time() - self.timers['llm_start']
            print(f"⏱️  LLM 调用结束: {elapsed:.2f}秒")
    
    def on_chain_start(self, serialized, inputs, **kwargs):
        name = serialized.get('name', 'unknown') if serialized else 'unknown'
        self.timers[f'chain_{name}_start'] = time.time()
    
    def on_chain_end(self, outputs, **kwargs):
        name = 'unknown'
        for key in self.timers:
            if key.startswith('chain_') and key.endswith('_start'):
                name = key.replace('chain_', '').replace('_start', '')
                elapsed = time.time() - self.timers.pop(key)
                print(f"⏱️  Chain [{name}] 耗时: {elapsed:.2f}秒")
                break


class TokenCounterMiddleware(BaseCallbackHandler):
    """Token 计数中间件：统计 token 使用量"""
    
    def __init__(self):
        self.total_tokens = 0
        self.call_count = 0
    
    def on_llm_end(self, response, **kwargs):
        if response.llm_output and 'token_usage' in response.llm_output:
            usage = response.llm_output['token_usage']
            self.call_count += 1
            tokens = usage.get('total_tokens', 0)
            self.total_tokens += tokens
            print(f"🔢 Token 统计 - 本次: {tokens} | 累计: {self.total_tokens}")


class CacheMiddleware(BaseCallbackHandler):
    """缓存中间件：相同输入直接返回缓存"""
    
    def __init__(self):
        self.cache = {}
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        cache_key = str(prompts)
        if cache_key in self.cache:
            print(f"💾 缓存命中!")
            # 注意：实际使用需要更复杂的逻辑来返回缓存结果
        else:
            print(f"💾 缓存未命中，调用 LLM...")
    
    def cache_result(self, prompts, result):
        self.cache[str(prompts)] = result


# ==================== 演示用的中间件组合 ====================

class MiddlewareChain:
    """中间件链管理器"""
    
    def __init__(self):
        self.middlewares = []
    
    def add(self, middleware):
        self.middlewares.append(middleware)
        return self
    
    def get_callbacks(self):
        return self.middlewares
    
    def get_stats(self):
        """获取统计信息"""
        stats = {}
        for mw in self.middlewares:
            if hasattr(mw, 'total_tokens'):
                stats['total_tokens'] = mw.total_tokens
            if hasattr(mw, 'timers'):
                stats['timers'] = mw.timers
        return stats


# ==================== 主程序 ====================

def main():
    print("\n" + "="*60)
    print("🎯 LangChain 中间件 Demo")
    print("="*60)
    
    # 创建中间件链
    middleware_chain = MiddlewareChain()
    middleware_chain.add(LoggerMiddleware())
    middleware_chain.add(TimerMiddleware())
    middleware_chain.add(TokenCounterMiddleware())
    
    # 创建 LLM
    llm = ChatDeepSeek(model="deepseek-chat", temperature=0.7)
    
    # 创建 Chain
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个简洁的助手，用一句话回答问题。"),
        ("human", "{question}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    # 测试问题
    questions = [
        "什么是 Python？",
        "LangChain 是什么？",
        "Docker 的作用是什么？"
    ]
    
    for question in questions:
        print(f"\n\n❓ 问题: {question}")
        print("-" * 40)
        
        result = chain.invoke(
            {"question": question},
            config={"callbacks": middleware_chain.get_callbacks()}
        )
        
        print(f"\n💡 回答: {result}")
    
    # 打印统计
    print("\n\n" + "="*60)
    print("📊 统计信息")
    print("="*60)
    stats = middleware_chain.get_stats()
    if 'total_tokens' in stats:
        print(f"总 Token 消耗: {stats['total_tokens']}")


if __name__ == "__main__":
    main()