import 'dotenv/config';
import Anthropic from "@anthropic-ai/sdk"
import {z} from 'zod'
import {zodOutputFormat} from "@anthropic-ai/sdk/helpers/zod"
const Cities = z.object({
    cities: z.array(z.object({
      name: z.string(),
      region: z.string(),
      why: z.string(),
    })).length(10),
  });
const client = new Anthropic({
    apiKey: process.env.ANTHROPIC_API_KEY
})
const message = await  client.messages.parse({
    model : "claude-sonnet-4-5", 
    max_tokens:1024, 
    messages : [
        {
            role: "user", 
            content : "Top 10 cities to visit in France"
        }
    ], 
    output_config : {format : zodOutputFormat(Cities)}
})
if(message.parsed_output) {
console.log(message.parsed_output.cities)
}

