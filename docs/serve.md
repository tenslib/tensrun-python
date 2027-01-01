# Use it from other programs

Lots of programs can talk to OpenAI. Most of them let you change the address they talk to, so if you run a model at an address of your own, they'll use that
instead. Nothing leaves your computer, and nothing is charged for. This page sets one up and connects to it from Python, from the command line, from a browser
and from another computer.

**You'll need** `pip install tensrun openai`, and 2.5 GB of space for the model, which downloads the first time.

## 1. Start it

```python
import tensrun

MODEL = "goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S"

server = tensrun.serve(MODEL, port=8080)
print("Running at", server.url)
```

`serve` returns at once, and the server works in the background until your program ends or you call `server.close()`. For a program that does nothing but serve,
two lines are enough:

```bash
python -c "import tensrun; tensrun.serve('goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S').wait()"
```

`wait` keeps it going until you press Ctrl-C.

## 2. Chat in your browser

Open <http://127.0.0.1:8080> and there's a page to chat on. The conversation stays in that tab, and is gone when you close it.

## 3. From Python, with OpenAI's library

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")

reply = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Name three things a lighthouse keeper would need."}],
    max_tokens=200,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(reply.choices[0].message.content)
```

The library insists on a key, and any word will do. `model` can be anything too, because there's only one model here. `extra_body` is for settings that OpenAI
doesn't have, and this one turns the model's reasoning off.

Streaming works as usual:

```python
stream = client.chat.completions.create(
    model="local", messages=[{"role": "user", "content": "Count from one to ten in words."}], stream=True,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

So do tools, pictures (if you started it with a `projector`), and answers that fit a schema:

```python
from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int

reply = client.chat.completions.parse(
    model="local", response_format=Person,
    messages=[{"role": "user", "content": "Who is this about, and how old are they? Alice turned 30 last week."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(reply.choices[0].message.parsed)
```

## 4. From a program you already have

Anything built on OpenAI's library reads two settings from the environment, so you may not need to change the program at all:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=none
python your_program.py
```

Programs with a settings page usually call it "OpenAI-compatible", "custom endpoint" or "base URL". Give them `http://127.0.0.1:8080/v1`.

## 5. From anything else

It's ordinary HTTP and JSON:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 200}'
```

| Address | What it's for |
|---|---|
| `/v1/chat/completions` | chat |
| `/v1/completions` | carrying on a piece of text |
| `/v1/embeddings`, `/v1/rerank` | searching by meaning, if the model is made for it |
| `/v1/models` | the model's name |
| `/health` | whether it's up |

## 6. An embedding server as well

One server has one model. For a second, start another at a different port:

```python
embedder = tensrun.serve("BAAI/bge-small-en-v1.5", port=8081)

search = OpenAI(base_url=embedder.url + "/v1", api_key="none")
answer = search.embeddings.create(model="local", input=["a cat on a mat", "a kitten on a rug", "how to bake bread"])
cat, kitten, bread = (item.embedding for item in answer.data)

def alike(a, b):
    return sum(x * y for x, y in zip(a, b))

print(f"cat and kitten: {alike(cat, kitten):.2f}, cat and bread: {alike(cat, bread):.2f}")
embedder.close()
```

## 7. From another computer

Normally only your own computer can connect. To let others on your network in, listen on every address, and ask for a key:

```python
import secrets

key = secrets.token_urlsafe(16)
shared = tensrun.serve(MODEL, host="0.0.0.0", port=8082, api_key=key)
print("Others can connect with the key", key)

friend = OpenAI(base_url="http://127.0.0.1:8082/v1", api_key=key)      # from another computer: this one's address, such as 192.168.1.20
print(friend.models.list().data[0].id)
shared.close()
```

- **Always set a key** when you do this. Without one, anybody on the network can use your model. You get a warning if you forget.
- **It isn't encrypted.** That's fine at home, and not for the internet. If you need to reach it from outside, use a VPN or put a web server with HTTPS in
  front.

## Good to know

- **One at a time.** The model answers one request and then the next. For a few people that's fine, and for many it means waiting.
- **If several programs or people take turns,** add `prompt_cache=2` when you start it. That's 2 GiB of memory for remembering their conversations, so they
  aren't read again from the beginning each time.
- **You can still use the model from Python.** `tensrun.run(MODEL, ...)` in the same program uses the one that's already open.
- **"Address already in use"** means another program has that port. Choose another number, or `port=0` to get a free one, and look at `server.url`.

```python
print(tensrun.run(MODEL, "Say goodbye.", thinking=False))
server.close()
```

## The whole program

A server you can leave running, with a key if you let others in:

```python
import argparse

import tensrun

parser = argparse.ArgumentParser(description="Serves a model with OpenAI's API, and a page to chat on.")
parser.add_argument("model", nargs="?", default="goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S")
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--key", help="lets other computers connect, with this key")

if __name__ == "__main__":
    args = parser.parse_args()
    with tensrun.serve(args.model, host="0.0.0.0" if args.key else "127.0.0.1", port=args.port, api_key=args.key) as server:
        print(f"Chat at {server.url}, or connect to {server.url}/v1. Ctrl-C stops it.")
        try:
            server.wait()
        except KeyboardInterrupt:
            print("Stopped.")
```
