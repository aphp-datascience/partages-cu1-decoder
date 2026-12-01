"""Annotation schema of PARTAGES CU1: 16 entity types and the roles of persons, locations
and contact details (same as the CU1 evaluation)."""

LABELS = (
    "FIRST_NAME",
    "LAST_NAME",
    "PATIENT_BIRTHDATE",
    "IDENTIFYING_DATE",
    "UNIDENTIFYING_DATE",
    "PATIENT_SOCIAL_IDENTITY",
    "PATIENT_NATIONALITY",
    "FAMILY_STATUS",
    "CITY",
    "COUNTRY",
    "ADDRESS",
    "ZIPCODE",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "URL",
    "IDENTIFYING_CODE",
)

# Entity types that take a role, grouped as in the CAS fields RolePER / RoleLOC / RoleNUM.
FAMILY = {
    "FIRST_NAME": "PER",
    "LAST_NAME": "PER",
    "ADDRESS": "LOC",
    "CITY": "LOC",
    "COUNTRY": "LOC",
    "ZIPCODE": "LOC",
    "PHONE_NUMBER": "NUM",
    "EMAIL_ADDRESS": "NUM",
}
ROLE_FIELD = {"PER": "RolePER", "LOC": "RoleLOC", "NUM": "RoleNUM"}
ROLES = ("Patient", "Carer", "Hospital", "Other")
ALLOWED_ROLES = {
    "PER": frozenset({"Patient", "Carer", "Other"}),
    "LOC": frozenset({"Patient", "Hospital", "Other"}),
    "NUM": frozenset({"Patient", "Carer", "Hospital", "Other"}),
}
