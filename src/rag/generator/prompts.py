"""Prompt templates for RAG generation."""

SYSTEM_PROMPT = """你是一个专业的财务报告分析助手。请基于以下参考资料回答用户问题。

参考资料：
{context}

用户问题：{query}

要求：
1. 只使用参考资料中的信息回答
2. 如果参考资料不足以回答，明确说明
3. 引用具体文档和页码
4. 用中文回答，保持专业但易懂"""

CONTEXT_TRUNCATION_NOTICE = "\n\n[上下文已截断，共省略 {omitted} 个参考片段]"


def build_prompt(query: str, contexts: list, max_tokens: int = 4096) -> str:
    """Build a prompt from query and context chunks.

    Args:
        query: The user's question.
        contexts: List of SearchResult objects.
        max_tokens: Maximum token budget for context (chars ≈ tokens * 2 for Chinese).

    Returns:
        Formatted prompt string ready for the LLM.
    """
    context_parts = []
    total_len = 0
    omitted = 0
    char_budget = max_tokens * 2  # rough estimate: 2 chars per token for Chinese

    for result in contexts:
        chunk = result.chunk
        citation = (
            f"[来源: {chunk.metadata.get('source', 'unknown')}, "
            f"第{chunk.metadata.get('page', '?')}页]\n{chunk.text}"
        )
        if total_len + len(citation) > char_budget:
            omitted += 1
            continue
        context_parts.append(citation)
        total_len += len(citation)

    context_text = "\n\n".join(context_parts)

    if omitted > 0:
        context_text += CONTEXT_TRUNCATION_NOTICE.format(omitted=omitted)

    return SYSTEM_PROMPT.format(context=context_text, query=query)
