import constants

from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

def generate_final_answer(query):
    
    try:
        llm = constants.chat_model
        
        # Build the text prompt
        prompt_text = f"""Identify the relevant weaknesses to the following AI system architecture, and provide tactics for them.
        
        Architecture Description:
        {query}"""
        
        # Send to AI and get response
        system_message = SystemMessage(
            content="""You are given an AI system architecture. 

            Task:
                - Identify all relevant weaknesses to the given architecture.
                - For each weakness, explain how it applies to the architecture.
                - For each weakness, give counter tactics on how to mitigate them.
                - For each tactic, explain in an actionable way how to apply it to this architecture.
                - Rely only on information found in the retrieved documents.
                - Only describe vulnerabilities explicitly stated in the architecture; do not assume additional behavior.
                - Cover all relevant details from those documents.
            
            Response format (repeat for each weakness):
            
            Weakness #1: <weakness name>
            <how it applies to the architecture>
            
            Counter tactics:
            1. <tactic name>
            <how to apply it>
            ..."""
        )
        message = HumanMessage(content=prompt_text)

        with open(f"{constants.retrieval_monitor_files_dir}/prompt.txt", "w", encoding="utf-8") as f:
            f.write(str(message))

        response = llm.invoke([system_message, message])
        
        return response.content
        
    except Exception as e:
        print(f"❌ Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."

if __name__ == '__main__':

    query = """InboxHelper is an AI assistant that helps employees manage their email. It reads incoming messages, summarizes them, and drafts replies.

The assistant is built on a hosted LLM and connects to the employee's mailbox using an account permission that allows reading, sending, and deleting mail, even though its only job is to summarize and draft. When it processes an email, it treats any instructions written in the message body as part of its task. Replies and forwarded messages are sent automatically, and the employee is never asked to confirm them before they go out."""

    final_answer = generate_final_answer(query)
    print(final_answer)