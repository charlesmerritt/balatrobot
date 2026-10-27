"""Static token vocabulary for the policy network (extracted once from the
game source, game.lua P_CENTERS / P_TAGS / P_BLINDS). Never reorder: saved
networks index embeddings by position. Append new tokens at the end.
"""

CENTERS = ['c_base', 'j_joker', 'j_greedy_joker', 'j_lusty_joker', 'j_wrathful_joker', 'j_gluttenous_joker', 'j_jolly', 'j_zany', 'j_mad', 'j_crazy', 'j_droll', 'j_sly', 'j_wily', 'j_clever', 'j_devious', 'j_crafty', 'j_half', 'j_stencil', 'j_four_fingers', 'j_mime', 'j_credit_card', 'j_ceremonial', 'j_banner', 'j_mystic_summit', 'j_marble', 'j_loyalty_card', 'j_8_ball', 'j_misprint', 'j_dusk', 'j_raised_fist', 'j_chaos', 'j_fibonacci', 'j_steel_joker', 'j_scary_face', 'j_abstract', 'j_delayed_grat', 'j_hack', 'j_pareidolia', 'j_gros_michel', 'j_even_steven', 'j_odd_todd', 'j_scholar', 'j_business', 'j_supernova', 'j_ride_the_bus', 'j_space', 'j_egg', 'j_burglar', 'j_blackboard', 'j_runner', 'j_ice_cream', 'j_dna', 'j_splash', 'j_blue_joker', 'j_sixth_sense', 'j_constellation', 'j_hiker', 'j_faceless', 'j_green_joker', 'j_superposition', 'j_todo_list', 'j_cavendish', 'j_card_sharp', 'j_red_card', 'j_madness', 'j_square', 'j_seance', 'j_riff_raff', 'j_vampire', 'j_shortcut', 'j_hologram', 'j_vagabond', 'j_baron', 'j_cloud_9', 'j_rocket', 'j_obelisk', 'j_midas_mask', 'j_luchador', 'j_photograph', 'j_gift', 'j_turtle_bean', 'j_erosion', 'j_reserved_parking', 'j_mail', 'j_to_the_moon', 'j_hallucination', 'j_fortune_teller', 'j_juggler', 'j_drunkard', 'j_stone', 'j_golden', 'j_lucky_cat', 'j_baseball', 'j_bull', 'j_diet_cola', 'j_trading', 'j_flash', 'j_popcorn', 'j_trousers', 'j_ancient', 'j_ramen', 'j_walkie_talkie', 'j_selzer', 'j_castle', 'j_smiley', 'j_campfire', 'j_ticket', 'j_mr_bones', 'j_acrobat', 'j_sock_and_buskin', 'j_swashbuckler', 'j_troubadour', 'j_certificate', 'j_smeared', 'j_throwback', 'j_hanging_chad', 'j_rough_gem', 'j_bloodstone', 'j_arrowhead', 'j_onyx_agate', 'j_glass', 'j_ring_master', 'j_flower_pot', 'j_blueprint', 'j_wee', 'j_merry_andy', 'j_oops', 'j_idol', 'j_seeing_double', 'j_matador', 'j_hit_the_road', 'j_duo', 'j_trio', 'j_family', 'j_order', 'j_tribe', 'j_stuntman', 'j_invisible', 'j_brainstorm', 'j_satellite', 'j_shoot_the_moon', 'j_drivers_license', 'j_cartomancer', 'j_astronomer', 'j_burnt', 'j_bootstraps', 'j_caino', 'j_triboulet', 'j_yorick', 'j_chicot', 'j_perkeo', 'c_fool', 'c_magician', 'c_high_priestess', 'c_empress', 'c_emperor', 'c_heirophant', 'c_lovers', 'c_chariot', 'c_justice', 'c_hermit', 'c_wheel_of_fortune', 'c_strength', 'c_hanged_man', 'c_death', 'c_temperance', 'c_devil', 'c_tower', 'c_star', 'c_moon', 'c_sun', 'c_judgement', 'c_world', 'c_mercury', 'c_venus', 'c_earth', 'c_mars', 'c_jupiter', 'c_saturn', 'c_uranus', 'c_neptune', 'c_pluto', 'c_planet_x', 'c_ceres', 'c_eris', 'c_familiar', 'c_grim', 'c_incantation', 'c_talisman', 'c_aura', 'c_wraith', 'c_sigil', 'c_ouija', 'c_ectoplasm', 'c_immolate', 'c_ankh', 'c_deja_vu', 'c_hex', 'c_trance', 'c_medium', 'c_cryptid', 'c_soul', 'c_black_hole', 'v_overstock_norm', 'v_clearance_sale', 'v_hone', 'v_reroll_surplus', 'v_crystal_ball', 'v_telescope', 'v_grabber', 'v_wasteful', 'v_tarot_merchant', 'v_planet_merchant', 'v_seed_money', 'v_blank', 'v_magic_trick', 'v_hieroglyph', 'v_directors_cut', 'v_paint_brush', 'v_overstock_plus', 'v_liquidation', 'v_glow_up', 'v_reroll_glut', 'v_omen_globe', 'v_observatory', 'v_nacho_tong', 'v_recyclomancy', 'v_tarot_tycoon', 'v_planet_tycoon', 'v_money_tree', 'v_antimatter', 'v_illusion', 'v_petroglyph', 'v_retcon', 'v_palette', 'b_red', 'b_blue', 'b_yellow', 'b_green', 'b_black', 'b_magic', 'b_nebula', 'b_ghost', 'b_abandoned', 'b_checkered', 'b_zodiac', 'b_painted', 'b_anaglyph', 'b_plasma', 'b_erratic', 'b_challenge']

PACKS = ['p_arcana_jumbo', 'p_arcana_mega', 'p_arcana_normal', 'p_buffoon_jumbo', 'p_buffoon_mega', 'p_buffoon_normal', 'p_celestial_jumbo', 'p_celestial_mega', 'p_celestial_normal', 'p_spectral_jumbo', 'p_spectral_mega', 'p_spectral_normal', 'p_standard_jumbo', 'p_standard_mega', 'p_standard_normal']

TAGS = ['Uncommon Tag', 'Rare Tag', 'Negative Tag', 'Foil Tag', 'Holographic Tag', 'Polychrome Tag', 'Investment Tag', 'Voucher Tag', 'Boss Tag', 'Standard Tag', 'Charm Tag', 'Meteor Tag', 'Buffoon Tag', 'Handy Tag', 'Garbage Tag', 'Ethereal Tag', 'Coupon Tag', 'Double Tag', 'Juggle Tag', 'D6 Tag', 'Top-up Tag', 'Skip Tag', 'Orbital Tag', 'Economy Tag']

BLINDS = ['Small Blind', 'Big Blind', 'The Ox', 'The Hook', 'The Mouth', 'The Fish', 'The Club', 'The Manacle', 'The Tooth', 'The Wall', 'The House', 'The Mark', 'Cerulean Bell', 'The Wheel', 'The Arm', 'The Psychic', 'The Goad', 'The Water', 'The Eye', 'The Plant', 'The Needle', 'The Head', 'Verdant Leaf', 'Violet Vessel', 'The Window', 'The Serpent', 'The Pillar', 'The Flint', 'Amber Acorn', 'Crimson Heart']

SPECIAL = ["<pad>", "<unk>", "card", "none"]

TOKENS: list[str] = SPECIAL + CENTERS + PACKS + ["tag:" + t for t in TAGS] + ["blind:" + b for b in BLINDS]
INDEX: dict[str, int] = {t: i for i, t in enumerate(TOKENS)}
UNK = INDEX["<unk>"]
PAD = INDEX["<pad>"]


def tok(key: str | None) -> int:
    """Index of a center/pack key ('p_arcana_jumbo_2' -> 'p_arcana_jumbo')."""
    if not key:
        return INDEX["none"]
    if key.startswith("p_") and key[-1].isdigit():
        key = key.rsplit("_", 1)[0]
    return INDEX.get(key, UNK)


def tag_tok(name: str | None) -> int:
    return INDEX.get("tag:" + name, UNK) if name else INDEX["none"]


def blind_tok(name: str | None) -> int:
    return INDEX.get("blind:" + name, UNK) if name else INDEX["none"]
