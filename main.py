import os
import traceback
from agents import RunConfig, Runner,Agent,RunContextWrapper,OpenAIChatCompletionsModel, TResponseInputItem,function_tool,input_guardrail,InputGuardrailTripwireTriggered,model_settings,set_tracing_disabled,ModelSettings,GuardrailFunctionOutput
from openai import AsyncOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
import asyncio
from prompt_toolkit import PromptSession
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found, please check your .env file.")


external_client=AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai")

model=OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)



model_settings=ModelSettings(
    temperature=0.7,
    # parallel_tool_calls=True

)
# config = RunConfig(
#     model=model,
#     model_provider=external_client,
#     tracing_disabled=False,
#     model_settings=model_settings
# )
set_tracing_disabled(disabled=True)

BOOK_DATABASE={
    "Atomic Habits": {"author": "James Clear", "copies": 3},
    "Rich Dad Poor Dad": {"author": "Robert T. Kiyosaki", "copies": 2},
    "Think and Grow Rich": {"author": "Napoleon Hill", "copies": 0},
    "The 10X Rule": {"author": "Grant Cardone", "copies": 5}
}

class UserInfo(BaseModel):
    name:str
    member_id:int

class Book(BaseModel):
    title:str
    author:str
    copies:int

class LibraryOutput(BaseModel):
    is_not_library_output:bool
    reasoning:str

guadrail_agent=Agent(
    name="Input Guadrail",
    instructions="You are a guadrial agent Check if the user is asking about library and books related questions.",
    output_type=LibraryOutput,
    model=model,
    
)

@input_guardrail
async def library_input_guardrail(ctx:RunContextWrapper[None],agent:Agent,input: str | list[TResponseInputItem])->GuardrailFunctionOutput:
    response=await Runner.run(guadrail_agent,input,context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=response.final_output,
        tripwire_triggered=response.final_output.is_not_library_output,
        
    )
@function_tool
async def book_search(book_title:str)->dict:
    book_title_lower=book_title.lower()
    matched_books=next((book for book in BOOK_DATABASE if book.lower()==book_title_lower),None)
    book_exits=matched_books is not None
    return{
        "book_name":matched_books or book_title,
        "book_exits":book_exits,
        "message":f"The Book {matched_books or book_title} {'is'if book_exits else "is not"} available in the Library"
    }

@function_tool
async def book_check(book_title:str)->dict:
    book_title_lower=book_title.lower()
    matched_books=next((book for book in BOOK_DATABASE if book.lower()==book_title_lower),None)
    copies=BOOK_DATABASE.get(matched_books,{"copies":0})["copies"] if matched_books else 0
    return{
        "book_name":matched_books or book_title,
        "copies":copies,
        "message":f"There{"are" if copies>0 else "are no"} {copies} of {book_title or matched_books} available"
    
    }

async def is_user_authenticated(self,context:RunContextWrapper[UserInfo])->bool:
    return isinstance(context,RunContextWrapper)and isinstance(context.context, UserInfo) and bool(context.context.member_id)   

@function_tool(is_enabled=is_user_authenticated)
async def book_agent(context:RunContextWrapper[UserInfo])->list[Book]:
    return [Book(title=book, author=details["author"], copies=details["copies"]) for book,details in BOOK_DATABASE.items()]


def dynamic_instructions(context: RunContextWrapper[UserInfo], agent: Agent[UserInfo]) -> str:
    return (
        f"Hello {context.context.name}, I am your librarian assistant. "
        "Handle all queries related to the library, such as finding books or checking their availability. "
        "Use the book_search to check if a book exists, book_check to see how many copies are available, "
        "and book_agent to list all books. For queries about a book's existence and availability, use both tools as needed. "
        "Ensure book names are matched case-insensitively."
    )


main_agent=Agent(
    name="Librarian Assistant",
    instructions=dynamic_instructions,
    model=model,
    model_settings=model_settings,
    tools=[book_search, book_check, book_agent],
    input_guardrails=[library_input_guardrail]
)

async def get_user_input():
    session = PromptSession("Enter your question (type 'exit' to quit): ")
    return await session.prompt_async()

async def main():
    user_context = UserInfo(name='Hammad', member_id=1234)
    
    while True:
        user_input = await get_user_input()
        
        # Check for exit condition
        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
            
        try:
            result = await Runner.run(
                main_agent,
                user_input,
                context=user_context,
                # run_config=config
            )
            print(result.final_output)
            # Optionally store conversation history
            # user_context.conversation_history.append(user_input)
        except InputGuardrailTripwireTriggered:
            print("Query is not library-related. Please ask about books or library services.")
        except Exception as e:
            if "429" in str(e):
                print("API quota exceeded. Please check your Gemini API plan and billing details at https://cloud.google.com/vertex-ai/docs/quotas.")
            elif "400" in str(e):
                print("Invalid API request. Please check the model configuration and try again.")
            else:
                print(f"An error occurred: {e}")
                print("Stack trace:")
                print(traceback.format_exc())

# Rebuild Pydantic models if necessary
Book.model_rebuild()
UserInfo.model_rebuild()
LibraryOutput.model_rebuild()

if __name__ == "__main__":
    asyncio.run(main())