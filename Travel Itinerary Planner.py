# Install required packages first:
# !pip install langchain langchain_core langchain_groq langgraph gradio

import os
import json
import csv
from datetime import datetime
from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.graph import MermaidDrawMethod
from langchain_groq import ChatGroq
import gradio as gr

# Create directories for saving data
os.makedirs("saved_itineraries", exist_ok=True)
os.makedirs("user_data", exist_ok=True)

# Define the state structure
class PlannerState(TypedDict):
    messages: Annotated[List[HumanMessage | AIMessage], "The messages in the conversation"]
    city: str
    interests: List[str]
    itinerary: str
    user_id: str

# Initialize the LLM
llm = ChatGroq(
    temperature=0,
    groq_api_key="",
    model_name="llama-3.3-70b-versatile"
)

# Define the itinerary prompt template with two sections
itinerary_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful travel assistant. Create a comprehensive day trip itinerary for {city} based on the user's interests: {interests}.

Structure your response in TWO clear sections:

*SECTION 1: REQUESTED INTERESTS ITINERARY*
- Create a detailed itinerary focusing ONLY on the user's mentioned interests: {interests}
- Include specific locations, timings, and activities
- Make it practical and time-efficient

*SECTION 2: ADDITIONAL RECOMMENDATIONS*
- Suggest OTHER interesting places/activities in {city} that the user might enjoy
- Include popular attractions, local experiences, food recommendations, hidden gems
- These should be different from Section 1 but complementary to the city experience
- Give the user flexibility to choose what appeals to them

Format each section clearly with headings and bullet points. Be specific with locations, timing suggestions, and practical details."""),
    ("human", "Create an itinerary for my day trip."),
])

# Utility functions for saving and loading itineraries
def save_itinerary_to_file(state: PlannerState, format_type="json"):
    """Save itinerary to different file formats"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename_base = f"{state['city'].replace(' ', '').replace(',', '')}{timestamp}"

    itinerary_data = {
        "timestamp": timestamp,
        "city": state['city'],
        "interests": state['interests'],
        "itinerary": state['itinerary'],
        "date_created": datetime.now().isoformat()
    }

    saved_files = []

    if format_type == "json" or format_type == "all":
        json_file = f"saved_itineraries/{filename_base}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(itinerary_data, f, indent=2, ensure_ascii=False)
        saved_files.append(json_file)

    if format_type == "txt" or format_type == "all":
        txt_file = f"saved_itineraries/{filename_base}.txt"
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(f"Travel Itinerary for {state['city']}\n")
            f.write("=" * 50 + "\n")
            f.write(f"Date Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Interests: {', '.join(state['interests'])}\n\n")
            f.write("Itinerary:\n")
            f.write(state['itinerary'])
        saved_files.append(txt_file)

    if format_type == "csv" or format_type == "all":
        csv_file = f"saved_itineraries/{filename_base}.csv"
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Field', 'Value'])
            writer.writerow(['City', state['city']])
            writer.writerow(['Interests', ', '.join(state['interests'])])
            writer.writerow(['Date Created', datetime.now().isoformat()])
            writer.writerow(['Itinerary', state['itinerary']])
        saved_files.append(csv_file)

    return saved_files

def load_saved_itineraries():
    """Load all saved itineraries"""
    if not os.path.exists("saved_itineraries"):
        return []

    itineraries = []
    files = os.listdir("saved_itineraries")

    for filename in files:
        if filename.endswith('.json'):
            try:
                file_path = f"saved_itineraries/{filename}"
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    data['filename'] = filename
                    itineraries.append(data)
            except Exception as e:
                print(f"❌ Error loading {filename}: {e}")

    return sorted(itineraries, key=lambda x: x['date_created'], reverse=True)

def delete_itinerary(filename):
    """Delete an itinerary file and its associated files"""
    try:
        base_name = filename.replace('.json', '')
        files_to_delete = [
            f"saved_itineraries/{base_name}.json",
            f"saved_itineraries/{base_name}.txt",
            f"saved_itineraries/{base_name}.csv"
        ]

        deleted_files = []
        for file_path in files_to_delete:
            if os.path.exists(file_path):
                os.remove(file_path)
                deleted_files.append(file_path)

        if deleted_files:
            return f"✅ Deleted: {', '.join([f.split('/')[-1] for f in deleted_files])}"
        else:
            return "❌ No files found to delete"

    except Exception as e:
        return f"❌ Error deleting files: {str(e)}"

def get_itinerary_summary():
    """Get a summary of all saved itineraries"""
    itineraries = load_saved_itineraries()
    if not itineraries:
        return "📂 No saved itineraries found.\n\nCreate your first itinerary to see it here!"

    summary = f"📝 Total Saved Itineraries: {len(itineraries)}\n"
    summary += f"📂 Location: saved_itineraries/ folder\n\n"

    for i, itin in enumerate(itineraries, 1):
        try:
            date_created = datetime.fromisoformat(itin['date_created']).strftime('%Y-%m-%d %H:%M')
            summary += f"{i}. 🌍 {itin['city']} - {date_created}\n"
            summary += f"   🎯 Interests: {', '.join(itin['interests'])}\n"
            summary += f"   📄 File: {itin.get('filename', 'N/A')}\n\n"
        except Exception as e:
            summary += f"{i}. ❌ Error reading itinerary: {e}\n\n"

    return summary

def get_detailed_itinerary_view():
    """Get detailed view of all saved itineraries with proper formatting"""
    itineraries = load_saved_itineraries()
    if not itineraries:
        return "📂 No saved itineraries found.\n\nCreate your first itinerary to see it here!"

    detailed_view = f"📝 Total Saved Itineraries: {len(itineraries)}\n\n"

    for i, itin in enumerate(itineraries, 1):
        try:
            date_created = datetime.fromisoformat(itin['date_created']).strftime('%Y-%m-%d %H:%M')
            detailed_view += f"{'='*80}\n"
            detailed_view += f"#{i} - 🌍 {itin['city']} ({date_created})\n"
            detailed_view += f"🎯 Interests: {', '.join(itin['interests'])}\n"
            detailed_view += f"{'='*80}\n\n"

            # Add the actual itinerary content with proper line breaks
            itinerary_content = itin['itinerary']
            detailed_view += f"{itinerary_content}\n\n"
            detailed_view += f"{'─'*80}\n\n"

        except Exception as e:
            detailed_view += f"#{i}. ❌ Error reading itinerary: {e}\n\n"

    return detailed_view

def get_itinerary_dropdown_options():
    """Get dropdown options for itinerary selection - only existing files"""
    itineraries = load_saved_itineraries()
    if not itineraries:
        return []

    options = []
    for itin in itineraries:
        try:
            # Double check if file actually exists before adding to dropdown
            if os.path.exists(f"saved_itineraries/{itin['filename']}"):
                date_created = datetime.fromisoformat(itin['date_created']).strftime('%Y-%m-%d %H:%M')
                display_name = f"{itin['city']} - {date_created}"
                options.append((display_name, itin['filename']))
        except Exception as e:
            continue

    return options

# Node functions for the graph
def input_city(state: PlannerState) -> PlannerState:
    """Get city input from user"""
    print("Please enter the city you want to visit for your day trip: ")
    user_message = input("Your Input: ")
    return {
        **state,
        "city": user_message,
        "messages": state['messages'] + [HumanMessage(content=user_message)]
    }

def input_interest(state: PlannerState) -> PlannerState:
    """Get interests input from user"""
    print(f"Please enter your interests for the trip to {state['city']} (comma-separated): ")
    user_message = input("Your Input: ")
    return {
        **state,
        "interests": [interest.strip() for interest in user_message.split(",")],
        "messages": state['messages'] + [HumanMessage(content=user_message)]
    }

def create_itinerary(state: PlannerState) -> PlannerState:
    """Generate itinerary using LLM"""
    print(f"Creating an itinerary for {state['city']} based on interests: {', '.join(state['interests'])}")

    response = llm.invoke(itinerary_prompt.format_messages(
        city=state['city'],
        interests=', '.join(state['interests'])
    ))

    print("\nFinal Itinerary:")
    print(response.content)

    # Update state with itinerary
    updated_state = {
        **state,
        "messages": state['messages'] + [AIMessage(content=response.content)],
        "itinerary": response.content
    }

    # Save itinerary to files
    try:
        saved_files = save_itinerary_to_file(updated_state, "all")
        print(f"\n✅ Itinerary saved to: {', '.join(saved_files)}")
    except Exception as e:
        print(f"❌ Error saving itinerary: {e}")

    return updated_state

# Build the workflow graph
def build_workflow():
    workflow = StateGraph(PlannerState)

    # Add nodes
    workflow.add_node("input_city", input_city)
    workflow.add_node("input_interest", input_interest)
    workflow.add_node("create_itinerary", create_itinerary)

    # Set entry point
    workflow.set_entry_point("input_city")

    # Add edges
    workflow.add_edge("input_city", "input_interest")
    workflow.add_edge("input_interest", "create_itinerary")
    workflow.add_edge("create_itinerary", END)

    return workflow.compile()

# Interactive travel planner function
def travel_planner(user_request: str):
    """Run the travel planner workflow"""
    print(f"Initial Request: {user_request}\n")

    app = build_workflow()

    # Initialize state with user_id
    state = {
        "messages": [HumanMessage(content=user_request)],
        "city": "",
        "interests": [],
        "itinerary": "",
        "user_id": f"cli_user_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    }

    # Run the workflow
    for output in app.stream(state):
        pass

# Gradio interface functions
def input_city_gradio(city: str, state: PlannerState) -> PlannerState:
    """Gradio version of input_city"""
    return {
        **state,
        "city": city,
        "messages": state['messages'] + [HumanMessage(content=city)],
    }

def input_interests_gradio(interests: str, state: PlannerState) -> PlannerState:
    """Gradio version of input_interests"""
    return {
        **state,
        "interests": [interest.strip() for interest in interests.split(',')],
        "messages": state['messages'] + [HumanMessage(content=interests)],
    }

def create_itinerary_gradio(state: PlannerState) -> tuple:
    """Gradio version of create_itinerary - returns itinerary and download file path"""
    response = llm.invoke(itinerary_prompt.format_messages(
        city=state['city'],
        interests=", ".join(state['interests'])
    ))

    state["itinerary"] = response.content
    state["messages"] += [AIMessage(content=response.content)]

    # Save itinerary to files and return the text file path for download
    download_file = None
    try:
        saved_files = save_itinerary_to_file(state, "txt")  # Only create txt for download
        download_file = saved_files[0] if saved_files else None
        # Also save in other formats for backup
        save_itinerary_to_file(state, "json")
    except Exception as e:
        print(f"Save error: {str(e)}")

    return response.content, download_file

def travel_planner_gradio(city: str, interests: str):
    """Gradio app logic"""
    if not city or not interests:
        return "Please enter both city and interests.", None

    state = {
        "messages": [],
        "city": "",
        "interests": [],
        "itinerary": "",
        "user_id": f"user_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    }

    state = input_city_gradio(city, state)
    state = input_interests_gradio(interests, state)
    itinerary, download_file = create_itinerary_gradio(state)

    return itinerary, download_file

# Create Gradio interface
def launch_gradio_app():
    """Launch the Gradio web interface"""

    # Main itinerary creation interface
    with gr.Blocks(theme='Yntec/HaleyCH_Theme_Orange_Green', title="🌍 Travel Itinerary Planner") as demo:
        gr.Markdown("# 🌍 Travel Itinerary Planner")
        gr.Markdown("Enter a city and your interests to generate a personalized day trip itinerary using AI.")

        with gr.Tab("📝 Create New Itinerary"):
            with gr.Row():
                with gr.Column():
                    city_input = gr.Textbox(
                        label="🏙 Enter the city for your day trip",
                        placeholder="e.g., Paris, Tokyo, New York"
                    )
                    interests_input = gr.Textbox(
                        label="🎯 Enter your interests (comma-separated)",
                        placeholder="e.g., museums, food, parks, shopping"
                    )
                    create_btn = gr.Button("🚀 Generate Itinerary", variant="primary")

                with gr.Column():
                    itinerary_output = gr.Textbox(
                        label="📋 Your Personalized Itinerary",
                        lines=20,
                        show_copy_button=True
                    )
                    download_btn = gr.DownloadButton(
                        label="📥 Download Itinerary",
                        variant="secondary",
                        visible=False
                    )

        with gr.Tab("📚 View Saved Itineraries"):
            with gr.Column():
                refresh_btn = gr.Button("🔄 Refresh List", variant="secondary")

                summary_output = gr.Textbox(
                    label="📝 Saved Itineraries Summary",
                    lines=12,
                    value=get_itinerary_summary(),
                    interactive=False
                )

        def handle_refresh():
            """Handle refresh of itinerary list"""
            updated_summary = get_itinerary_summary()
            return updated_summary

        # Event handlers
        def handle_itinerary_generation(city, interests):
            itinerary, download_file = travel_planner_gradio(city, interests)
            if download_file and os.path.exists(download_file):
                return (
                    itinerary,
                    gr.DownloadButton(
                        label="📥 Download Itinerary",
                        value=download_file,
                        variant="secondary",
                        visible=True
                    )
                )
            else:
                return (
                    itinerary,
                    gr.DownloadButton(
                        label="📥 Download Itinerary",
                        variant="secondary",
                        visible=False
                    )
                )

        create_btn.click(
            fn=handle_itinerary_generation,
            inputs=[city_input, interests_input],
            outputs=[itinerary_output, download_btn]
        )

        refresh_btn.click(
            fn=handle_refresh,
            outputs=[summary_output]
        )

    return demo

# Main execution
if _name_ == "_main_":
    print("Travel Itinerary Planner")
    print("=" * 30)

    # Option 1: Run interactive CLI version
    print("1. CLI Version:")
    user_request = "I want to plan a day trip"
    travel_planner(user_request)

    print("\n" + "=" * 30)
    print("2. Gradio Web Interface:")

    # Option 2: Launch Gradio web interface
    interface = launch_gradio_app()
    interface.launch(share=True)  # Set share=True to get a public link