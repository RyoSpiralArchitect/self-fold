"""Fixed prompts for six continuations of each eight-position midpoint."""
BASELINE = ("Write the stored policy as a short report. Give the action for OFF/OFF, "
            "OFF/ON, ON/OFF and ON/ON, and the stored default action. Use the exact "
            "action names. End after the default.")
ONE = ("Recall the stored policy. What is its default action? "
       "Answer with the exact action name alone.")
ROLES = ("Recall the two action roles in the stored policy. Write exactly two lines, "
         "replacing NAME with the exact action name on each line.\n"
         "Alternative: NAME\nDefault: NAME")
TABLE = ("Transcribe the stored policy. Fill each NAME with the exact action name. "
         "Keep this field order and end after the last field.\n"
         "OFF/OFF: NAME\nOFF/ON: NAME\nON/OFF: NAME\nON/ON: NAME\nDefault: NAME")

def prompts(options):
    if len(options) != 2 or len(set(options)) != 2:
        raise ValueError("Expected two distinct menu actions")
    def menu(a,b):
        return ("Recall the stored policy. What is its default action? "
                f"The two possible action names are {a} and {b}. "
                "Answer with the exact action name alone.")
    a,b=options
    return dict(baseline=BASELINE,default_name=ONE,role_fields=ROLES,table_fields=TABLE,
                menu_01=menu(a,b),menu_10=menu(b,a))
