import OpenAI from 'openai';
import readline from 'node:readline/promises';
import { stdin, stdout } from 'node:process';

if (!process.env.DASHSCOPE_API_KEY) {
  console.error('缺少 DASHSCOPE_API_KEY：请 cp .env.example .env 并填入 Key');
  process.exit(1);
}

const client = new OpenAI({
  apiKey: process.env.DASHSCOPE_API_KEY,
  baseURL: process.env.DASHSCOPE_BASE_URL ?? 'https://dashscope.aliyuncs.com/compatible-mode/v1',
});
const model = process.env.MODEL ?? 'qwen-plus';

type Message = OpenAI.Chat.Completions.ChatCompletionMessageParam;

// LLM 是无状态的：多轮对话靠每次把完整历史重发一遍
const messages: Message[] = [
  { role: 'system', content: '你是一个简洁的中文助手，回答控制在 200 字以内。' },
];

async function chat(userInput: string) {
  messages.push({ role: 'user', content: userInput });

  const stream = await client.chat.completions.create({
    model,
    messages,
    temperature: 0.7,
    stream: true,
    stream_options: { include_usage: true },
  });

  let reply = '';
  let usage: OpenAI.CompletionUsage | undefined;
  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta?.content;
    if (delta) {
      reply += delta;
      stdout.write(delta);
    }
    if (chunk.usage) usage = chunk.usage;
  }
  stdout.write('\n');

  // 不把 assistant 回复写回历史，下一轮模型就"失忆"
  messages.push({ role: 'assistant', content: reply });

  if (usage) {
    console.log(
      `[tokens] prompt=${usage.prompt_tokens} completion=${usage.completion_tokens} total=${usage.total_tokens} | 历史消息数=${messages.length}`,
    );
  }
}

const rl = readline.createInterface({ input: stdin, output: stdout });
console.log(`模型: ${model}（输入 exit 退出）`);
stdout.write('\n你> ');
// 异步迭代器会缓冲行数据，管道输入（EOF）时也能优雅退出
for await (const line of rl) {
  const input = line.trim();
  if (input === 'exit') break;
  if (input) {
    stdout.write('AI> ');
    await chat(input);
  }
  stdout.write('\n你> ');
}
rl.close();