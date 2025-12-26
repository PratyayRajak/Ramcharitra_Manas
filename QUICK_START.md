# Quick Start Guide

## 🚀 Launch the Web UI

### Option 1: Fast Demo (Recommended for Showcase) ⚡
**Instant responses! Perfect for demos.**

```bash
python app_fast.py
```
Open: **http://127.0.0.1:7861**

- ✅ **Super fast** (2-3 seconds)
- ✅ Uses RAG retrieval only
- ✅ Shows actual verses from Ramcharitmanas
- ✅ Perfect for quick showcase

### Option 2: Full Version (Complete RAG + LoRA) 🎯
**AI-generated answers with fine-tuned model.**

```bash
python app.py
```
Open: **http://127.0.0.1:7860**

- ⏱️ First query takes ~30 seconds (loads AI model)
- ✅ AI-generated contextual answers
- ✅ Uses fine-tuned Phi-2 with LoRA
- ✅ Subsequent queries are faster

### Quick Launcher (Choose on startup)
```bash
launch_ui.bat
```
- Prompts you to choose Fast or Full version

## 💡 How to Use

1. **Type your question** in the text box
2. **Click "Get Answer"** button
3. **See the answer!**

### Example Questions:
- What does verse 1 from Balkand say?
- Tell me about the first doha
- What is mentioned in the beginning verses?

## ⚡ Speed Comparison

| Version | First Query | Next Queries | Answer Type |
|---------|-------------|--------------|-------------|
| **Fast Demo** | 2-3 sec | 1-2 sec | Direct verses |
| **Full (LoRA)** | 30 sec | 5-10 sec | AI-generated |

**Tip:** Use Fast Demo for showcasing, Full version for best quality!

**Jai Shri Ram** 🙏
