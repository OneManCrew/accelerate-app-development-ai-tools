import os
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
from langchain import LangChainAgent, LangChainTask
import asyncio

async def main() -> None:
    """
    Demonstrates the use of LangChain and Transformers for rapid app development.
    This example uses a pre-trained Transformer model to classify text sentiment
    and integrates with LangChain for task orchestration.
    """
    # Load environment variables for API keys
    openai_api_key = os.getenv('OPENAI_API_KEY')
    if not openai_api_key:
        raise EnvironmentError("OPENAI_API_KEY not found in environment variables")

    # Initialize the sentiment analysis pipeline
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

    # Define a LangChain task for sentiment analysis
    class SentimentAnalysisTask(LangChainTask):
        async def run(self, text: str) -> str:
            """Perform sentiment analysis on the input text."""
            result = sentiment_pipeline(text)
            return result[0]['label']

    # Create a LangChain agent and add the task
    agent = LangChainAgent(api_key=openai_api_key)
    sentiment_task = SentimentAnalysisTask(name="Sentiment Analysis")
    agent.add_task(sentiment_task)

    # Execute the task asynchronously
    text_to_analyze = "This new AI tool is incredibly useful for rapid app development!"
    sentiment = await agent.execute_task(sentiment_task.name, text=text_to_analyze)
    print(f"Sentiment: {sentiment}")

# Run the main function
if __name__ == "__main__":
    asyncio.run(main())