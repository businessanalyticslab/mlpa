# First session

**New to Python?** Open [P01](https://businessanalyticslab.github.io/mlpa/#P01). Before running anything, estimate how many ₹40 drinks cover ₹1,800 of rent if each costs ₹18 to make. Check the answer with the slider. Now change a line of Python and see whether the two methods agree.

## Choose a workspace

| Workspace | First action | How to check |
|---|---|---|
| Course website | Pick a case and move the slider or draw on the grid | Results change immediately. Expand Python to read the calculation. |
| Colab | Open in Colab, sign in to run, save a copy in Drive, then run all | Each code cell shows its result. Change one value and rerun the dependent cells. |
| Spyder | Download a lesson script. Select the environment containing the course packages. Press F5. | Compare the console and Plots pane with the worked notebook. |
| Jupyter or VS Code | Open the notebook in a Python kernel with the packages installed | Restart the kernel and run all before handing in. |

## Local setup

Extract the [full archive](https://github.com/businessanalyticslab/mlpa/archive/refs/heads/main.zip). The website opens from index.html even without a connection. Keep the assets directory beside it. For Python, open a terminal inside the extracted folder. We used Python 3.11.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS and Linux. Then run the following in the activated terminal.

```bash
python -m pip install -r requirements.txt
python -m pip install .
python -c "import mlpa; print(mlpa.rfm().shape)"
```

You should see (236, 3). If Spyder uses a different interpreter, install the packages in its environment instead. For local notebooks, install JupyterLab and ipykernel in the chosen environment. The package is optional for the lessons themselves.

## First-day challenge

Open [M13](https://businessanalyticslab.github.io/mlpa/#M13) and select Next example once from a fresh load. Ask a friend to name the digit. Shift right once. Record the two scores and bring the result back when you study pixels.

## Can I skip ahead?

Try these without notes. Compute contribution on two units sold at ₹100 with a ₹65 unit cost. Explain why one invoice can appear twice in a sales table. Predict the shape after reshaping 64 values into eight rows. Describe one way an overall rate could hide a problem.

**Self-check** · ₹70, two products on one receipt, (8, 8), and an average that hides slow service in one channel. Review P05, P06, P04 and P08 respectively if any answer was unclear.

## Troubleshooting

- **NameError** means the variable is unavailable. Run earlier cells in order after restarting.
- **ModuleNotFoundError** usually means the kernel and installation environments differ. Print `sys.executable` after importing sys to check.
- **Blank 3D view** can occur when WebGL is unavailable. Use the three static views in M09 or run the Plotly cell in Colab.
- **Different numbers** can follow a changed seed or library version. Record the environment and distinguish small numerical variation from a different conclusion.
- Site completion marks are stored only in the current browser. Save your coursework separately. Use fictional or approved data in shared notebooks.
