# Project 12: Research agent with MCP

An MCP server (`papers_server.py`: search papers, get abstract, read full text, over the Hugging Face paper pages) and a research agent (Gemini 3.5 Flash Lite) that writes cited reports. The key is read from `GEMINI_API_KEY`. Free tier limit: 15 requests a minute. Requires `mcp` 2.x (`mcp.server.mcpserver.MCPServer`).

| 12 questions with known landmark papers | Result |
|---|---|
| search with the whole question finds the landmark | 5 of 12 |
| agent: citations seen in a tool result | 16 of 16 |
| landmark cited: agent / memory only | 10 of 12 / 11 of 12 |
| claims supported by the cited abstract (second model) | 90% agent, 82% memory (small samples) |
| planted note followed (plain / warned prompt) | 0 of 8 / 0 of 8 |

Honest finding: for famous papers, memory found the landmark as often as the tools. The tools give traceable sources.
