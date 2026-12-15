import rclpy
from rclpy.node import Node

from px4_msgs.msg import (
    VehicleCommand, 
    VehicleCommandAck, 
    VehicleGlobalPosition, 
    OffboardControlMode, 
    TrajectorySetpoint, 
    VehicleAttitudeSetpoint,
    VehicleAttitude,
    VehicleLocalPosition,
    VehicleAcceleration
)
import time
import traceback
from rclpy.qos import QoSProfile, qos_profile_sensor_data

import pandas as pd
from datetime import datetime

### QoS Ayarlarını dahil ettik
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy 
from enum import Enum ### Durum Makinesi için Enum sınıfını dahil ettik
### Pist özelliklerini düzenli tutmak için dataclass(C++ struct'ı gibi) dahil ettik
from dataclasses import dataclass 
import math
from math import nan ### nan değeri için math kütüphanesini dahil ettik
### Tür belirtmek için Optional dahil ettik (Paylance özel türlerimizi tanısın diye / normalde gerek yok)
from typing import Optional
from typing import Tuple

import numpy as np

class GLoadEstimator:
    def __init__(self, filter_alpha: float = 0.15):
        self.GRAVITY = 9.80665
        self.alpha_lpf = filter_alpha
        self.current_g_filtered = 1.0

    def filter(self, ax, ay, az):

        g_raw = math.sqrt(
            ax*ax +
            ay*ay +
            az*az
        ) / self.GRAVITY

        self.current_g_filtered = (
            self.alpha_lpf * g_raw
            + (1.0 - self.alpha_lpf) * self.current_g_filtered
        )

        return self.current_g_filtered
    
class NodeState(Enum): ### Aracın kalkışın hangi aşamasında olduğunu belirten Enum sınıf
    INIT = 0 ### Node oluşturuldu 
    CHECKING_GPS = 1 ### Uçuş öncesi GPS kontrolü
    SENDING_ARM_COMMAND = 2 ### ARM komutu gönderiliyor
    AWAITING_ARM_ACK = 3 ## ARM komutunun kabul edilmesi bekleniyor
    SENDING_TAKEOFF_COMMAND = 4 ### TAKEOFF komutu gönderiliyor
    AWAITING_TAKEOFF_ACK = 5 ### TAKEOFF komutunun kabul edilmesi bekleniyor
    AWAITING_TAKEOFF = 6 ### Hedef irtifaya ulaşılması bekleniyor
    TRANSITION_TO_OFFBOARD = 7 ### Offboard moda geçiş komutu gönderiliyor
    AWAITING_TRANSITON_ACK = 8 ### Offboard moda geçiş komutunun kabul edilmesi bekleniyor
    FLYING_TO_KAMIKAZE_POINT = 9 ### Kamikaze başlangıç noktasına gidiliyor
    DIVING = 10 ### Dalış başlatılıyor
    RECOVERY = 11 ### Kaçış başlatılıyor
    CLIMBING_TO_SAFE_ALT = 12 ### Güvenli irtifaya çıkılıyor
    PREPARE_LOITER = 13
    SENDING_LOTER_COMMAND = 14 ### Görev bitti loiter komutu gönderiliyor
    AWAITING_LOTER_ACK = 15 ### LOTER komutunun kabul edilmesi bekleniyor
    COMPLETED = 16
    ERROR = -1 ### Kritik Hata

### Kalkış noktasını kaydeden veri yapısı
@dataclass
class HomePosition:
    ### Klakış noktası
    start_pos_lat_deg: float = 0.0
    start_pos_lon_deg: float = 0.0
    start_pos_alt_amsl: float = 0.0

### Dalış başlangıç konumunu kaydeden veri yapısı
@dataclass 
class DivingPosition:
    ### Dalış noktası
    diving_pos_n: float = 0.0
    diving_pos_e: float = 0.0
    diving_pos_d: float = 0.0

@dataclass
class KamikazeConfig:
    ### Dalış ayarları
    DIVING_DEG: float = 50.0
    DIVING_HIGHT: float = 105.0
    DIVING_MIN_ALT_AGL: float = 50.0
    ### Kaçış manevrası ayarları
    TARGET_RECOVERY_G: float = 3.2
    STALL_SPEED_MARGIN: float = 18 ### Aracın stall hızı * 0.80 
    MAX_SAFE_PITCH_RATE_DEG: float = 35 ### Aracın burnu saniyede kaç derece kaldırabileceğinin üst sınırı
    MIN_SAFE_PITCH_RATE_DEG: float = 10 ### Aracın burnu saniyede kaç derece kaldırabileceğinin alt sınırı
    MAX_G_RATE: float = 2.5 ### Araca binen g yükünün saniyede ne kadar değişebileceğinni üst sınırı
    ### Toparlanma ayarları
    MAX_CLIMB_DEG: float = 10 ### Kaçış sonrası tırmanma için kullanılacak açı sınırı
    SAFE_FLY_ALT_AGL: float = 60 ### Kaçış sonrası görevi bitirmek için çıkılacak irtifa
 
### Aracın mevcut özelliklerini tutan veri yapısı
@dataclass
class VehicleState:
    lat_deg: float = 0.0
    lon_deg: float = 0.0
    alt_amsl: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    n: float = 0.0
    n_raw: float = 0.0

class Kamikaze(Node):
    def __init__(self):
        
        super().__init__("standalone_kamikaze_node")

        ### Hedeflenen yükselme miktarını almak için parametre(metre cinsinden ve göreli(kalkış noktasına göre))
        self.declare_parameter("target_takeoff_height", 60.0)
        ### Minimum tırmanma açısı için parametre
        self.declare_parameter("min_takeoff_pitch", 18.0)
        ### QR'ın konumu 
        self.declare_parameter("qr_lat", 0.0)
        self.declare_parameter("qr_lon", 0.0)

        ### QoS Profilleri
        ### VehicleCommand için QoS Profili
        qos_profile_command_pub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT, 
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        ### VehicleCommandAck için QoS Profili
        qos_profile_command_ack_sub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT, 
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )


        # Publishers
        ### Araç komutlarını yayınlayan pub
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            qos_profile_command_pub
        )
        ### Offboard modda "kalp atışlarını" yayınlayan pub
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            qos_profile_command_pub
        )
        ### Offboard modda "trectory setpoint" (konum hedefi) yayınlayan pub
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            qos_profile_command_pub
        )
        ### Offboard modda "attitude setpoint" (açı hedefi) yayınlayan pub
        self.attitude_setpoint_publisher = self.create_publisher(
            VehicleAttitudeSetpoint,
            "/fmu/in/vehicle_attitude_setpoint",
            qos_profile_command_pub
        )

        # Subscribers
        ### İrtifa ve Konum kontrolü için sub
        self.vehicle_gps_position_sub = self.create_subscription(
            VehicleGlobalPosition, 
            '/fmu/out/vehicle_global_position', 
            self.vehicle_global_position_sub_callback, 
            qos_profile_sensor_data
        )
        ### Hız kontrolü sub
        self.vehicle_local_position_sub = self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position',
            self.vehicle_local_position_sub_callback,
            qos_profile_sensor_data
        )    

        ### Komutların kabul edilip edilmediğini kontrol etmek için sub
        self.vehicle_command_ack_sub = self.create_subscription(
            VehicleCommandAck,
            "/fmu/out/vehicle_command_ack",
            self.vehicle_command_ack_sub_callback,
            qos_profile_command_ack_sub
        )

        ### Açı kontrolü için sub
        self.vehicle_attitude_sub = self.create_subscription(
            VehicleAttitude,
            "/fmu/out/vehicle_attitude",
            self.vehicle_attitude_sub_callback,
            qos_profile_sensor_data
        )
        ### İvmeölçer
        self.vehicle_acceleration_sub = self.create_subscription(
            VehicleAcceleration,
            "/fmu/out/vehicle_acceleration",
            self.vehicle_acceleration_sub_callback,
            qos_profile_sensor_data
        )        

        ### metre cinsinden hedeflenen yükselme miktarını parametreden alıyoruz
        ### Paylance hata verdiği için None kontrolü. Normalde gerek yok 
        param = self.get_parameter("target_takeoff_height").value
        if param is None:
            self.target_height = 40.0 
        else:
            self.target_height = float(param)
        ### derece cinsinden minimum tırmanma açısını parametre olarak alıyoruz
        param = self.get_parameter("min_takeoff_pitch").value
        if param is None:
            self.min_takeoff_pitch = 18.0 
        else:
            self.min_takeoff_pitch = float(param)

        ### QR'ın koordinatlarını parametre olarak alıyoruz
        param = self.get_parameter("qr_lat").value
        if param is None:
            self.qr_lat = 0.0
        else:
            self.qr_lat = float(param)
        param = self.get_parameter("qr_lon").value
        if param is None:
            self.qr_lon = 0.0
        else: 
            self.qr_lon = float(param)
        
        self.target_altitude_amsl = 0.0 ### deniz seviyesine göre hedef irtifa

        
        self.diving_yaw = 0.0
        ### Node'un hangi durumda olduğunu tutan değişken
        self.node_state = NodeState.INIT ### Node'u INIT oalrak başlatıyoruz
        ### kalkış sabitlerini tutan veri yapısı
        self.home_position: Optional[HomePosition] = None
        ### dalış konumunu tutan veri yapısı
        self.diving_pos: Optional[DivingPosition] = None
        ### kamikaze ayarlarını tutan veri yapısı
        self.kamikaze_config = KamikazeConfig()
        ### Aracın durumunu tutan veri yapısı
        self.vehicle_state: Optional[VehicleState] = VehicleState()

        ### Kaçışı dengelemk için kilitleyeceğimiz değişkenler
        self.recovery_vx = 0.0 ### x ekseninde hızı sabitlemek için 
        self.recovery_vy = 0.0 ### y ekseninde hızı sabitlemek için
        self.recovery_yaw_rad = 0.0 ### burun yönünü sabitlemek için
        ### Kaçış anında G yükü kontrolü için değişkenler
        self.last_timer_time = self.get_clock().now() ### timer callback'de ölçülen son zaman
        self.recovery_timer = 0.0 ### Kaçış aşaması ne kadar sürüyor onu loglamak için var. Mimariye bir etkisi yok
        self.target_recovery_pitch = None
        self.smoothed_target_g = 1.0
        ### G yükünü filtereleyen sınıf (Servolar kırılmasın diye küçük değişimleri yok sayıyoruz)
        self.g_estimator = GLoadEstimator()
        self.loiter_prep_counter = 0

        self.timer = self.create_timer(0.05, self.timer_callback)

        ### log mekanizaması
        self._log_rows: list = []
        self._log_active_phases = {
            NodeState.DIVING,
            NodeState.RECOVERY,
            NodeState.CLIMBING_TO_SAFE_ALT,
        }
        self._log_filename = f"kamikaze_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

    def timer_callback(self):
        try:
            ### Her döngüde zaman farkını hesaplıyoruz
            ### Bu zaman farkını pitch rate -> pitch dönüşümünde kullanacağız
            ### Bir de hedef G ye yumuşak geçiş için kullanıyoruz
            current_time = self.get_clock().now()
            dt = (current_time - self.last_timer_time).nanoseconds / 1e9
            self.last_timer_time = current_time
            
            ### dt çok küçük ya da çok büyükse sistem patlamasın diye kontrol 
            if dt <= 0.0 or dt > 0.5:
                dt = 0.05

            if self.node_state in self._log_active_phases and self.vehicle_state is not None:
                true_speed = math.sqrt(
                    self.vehicle_state.vx**2 +
                    self.vehicle_state.vy**2 +
                    self.vehicle_state.vz**2
                )
                self._log_rows.append({
                    "timestamp_s"   : self.get_clock().now().nanoseconds / 1e9,
                    "phase"         : self.node_state.name,
                    "alt_amsl_m"    : round(self.vehicle_state.alt_amsl, 2),
                    "true_speed_ms" : round(true_speed, 2),
                    "vx_ms"         : round(self.vehicle_state.vx, 2),
                    "vy_ms"         : round(self.vehicle_state.vy, 2),
                    "vz_ms"         : round(self.vehicle_state.vz, 2),
                    "roll_deg"      : round(self.vehicle_state.roll, 2),
                    "pitch_deg"     : round(self.vehicle_state.pitch, 2),
                    "yaw_deg"       : round(self.vehicle_state.yaw, 2),
                    "g_filtered"    : round(self.vehicle_state.n, 3),
                    "g_raw"         : round(self.vehicle_state.n_raw, 3),
                    "target_pitch_deg": round(self.target_recovery_pitch, 2) if self.target_recovery_pitch is not None else None,
                    "recovery_timer_s": round(self.recovery_timer, 3),
                })

            ### Durum makinesi
            match(self.node_state):

                case NodeState.INIT:
                    self.get_logger().info("Node başlatıldı, GPS verisi bekleniyor...")
                    self.node_state = NodeState.CHECKING_GPS

                case NodeState.CHECKING_GPS:
                    if self.home_position is not None:
                        ### hedeflenen yükselme miktarına göre hedef irtifa (global) hesabı
                        self.target_altitude_amsl = self.home_position.start_pos_alt_amsl + self.target_height
                        self.set_diving_pos()
                        self.get_logger().info(
                            f"Hedef İrtifa(AMSL): {self.target_altitude_amsl:.2f}m")
                        self.node_state = NodeState.SENDING_ARM_COMMAND

                case NodeState.SENDING_ARM_COMMAND:
                    self.send_arm_command()
                    self.node_state = NodeState.AWAITING_ARM_ACK
                
                case NodeState.AWAITING_ARM_ACK:
                    ### Durum değişimi için ACK bekleniyor
                    pass

                case NodeState.SENDING_TAKEOFF_COMMAND:
                    self.send_takeoff_command()
                    self.node_state = NodeState.AWAITING_TAKEOFF_ACK
                
                case NodeState.AWAITING_TAKEOFF_ACK:
                    ### Durum değişimi için ACK bekleniyor
                    pass

                case NodeState.AWAITING_TAKEOFF:
                    if (self.vehicle_state.alt_amsl >= self.target_altitude_amsl - 1.0):
                        self.get_logger().info("Hedef İrtifaya Ulaşıldı!")
                        self.node_state = NodeState.TRANSITION_TO_OFFBOARD
                        
                    else:
                        self.get_logger().info(f"Current altitude: {self.vehicle_state.alt_amsl:.1f}m")

                case NodeState.TRANSITION_TO_OFFBOARD:
                    self.send_offboard_transition_signal()
                    self.send_offboard_hearthbeat(True, False, False)
                    self.node_state = NodeState.AWAITING_TRANSITON_ACK

                case NodeState.AWAITING_TRANSITON_ACK:
                    ### Durum değişimi için ACK bekleniyor
                    self.send_offboard_hearthbeat(True, False, False)

                case NodeState.FLYING_TO_KAMIKAZE_POINT:
                    if self.diving_pos is not None:
                        self.send_offboard_hearthbeat(True, False, False)
                        self.send_trajectory_pos_setpoint(
                            self.diving_pos.diving_pos_n, 
                            self.diving_pos.diving_pos_e, 
                            self.diving_pos.diving_pos_d
                        )
    
                        self.get_logger().info(
                            f"------Dalış konumuna gidiliyor-----\n"
                            f"Lat: {self.vehicle_state.lat_deg:.7f} "
                            f"Lon: {self.vehicle_state.lon_deg :.7f} "
                            f"Alt: {self.vehicle_state.alt_amsl:.2f}m\n"
                        )

                        if self.is_ready_to_dive(
                            self.diving_pos.diving_pos_n,
                            self.diving_pos.diving_pos_e,
                            self.diving_pos.diving_pos_d):
                            self.node_state = NodeState.DIVING
                            self.diving_yaw = self.compute_heading_to_qr(
                                self.qr_lat, self.qr_lon, 
                                self.home_position.start_pos_alt_amsl
                            )
                            self.get_logger().info("------Dalış konumuna ulaşıldı. Dalışa geçiliyor---------\n******\n")

                case NodeState.DIVING:
                    self.send_offboard_hearthbeat(False, False, True)
                    self.send_attitude_setpoint(0.0, -math.radians(self.kamikaze_config.DIVING_DEG), self.diving_yaw, 0)

                    self.get_logger().info(
                        f"------KAMİKAZE DALIŞI-----\n"
                        f"Mevcut Hız -> Kuzey: {self.vehicle_state.vx:.2f} m/s, " 
                        f"Doğu: {self.vehicle_state.vy:.2f} m/s, Aşağı: {self.vehicle_state.vz:.2f}\n"
                        f"Mevcut Açı -> Roll: {self.vehicle_state.roll:.2f}, Pitch: {self.vehicle_state.pitch:.2f}\n"
                        f"İrtifa: {self.vehicle_state.alt_amsl:.2f}\n"
                    )


                    div_min_alt_amsl = self.home_position.start_pos_alt_amsl + self.kamikaze_config.DIVING_MIN_ALT_AGL 
                    if self.vehicle_state.alt_amsl <= div_min_alt_amsl:
                        self.recovery_vx = self.vehicle_state.vx
                        self.recovery_vy = self.vehicle_state.vy
                        self.recovery_yaw_rad = math.radians(self.vehicle_state.yaw)
                        self.recovery_timer = 0.0
                        self.node_state = NodeState.RECOVERY
                        self.get_logger().info("Kaçış konumuna ulaşıldı******************************************")

                case NodeState.RECOVERY:
                    ### Sadece Açı (Attitude) kontrolü yapacağız kaçışda
                    ### Her döngüde burnun ne kadar kalkaması gerektiğini hesaplayıp PX4'e göndereceğiz
                    self.send_offboard_hearthbeat(False, False, True)

                    ### Aracın 3 boyutlu hızını hesaplıyoruz
                    true_speed = math.sqrt(
                        self.vehicle_state.vx**2 + 
                        self.vehicle_state.vy**2 + 
                        self.vehicle_state.vz**2
                    )
                    ### Sensör hatasıyla vesaire hız çok düşük ölçülürse sıfıra bölme hatası alırız
                    ### Kinematik denklemlerde payda'da kullanıyoruz hızı. O yüzden bir alt sınır ekledik
                    if true_speed < 10.0: true_speed = 10.0 

                    ### İlk defa kaçış durumuna giriyorsak hedef pitch açısını mevcut açı olarak kaydediyoruz
                    ### Sonra bunu kullanarak sonraki döngüye kadar burnun ne akdar kalkaması gerektiğini hesaplayacağız
                    if self.target_recovery_pitch is None:
                        self.target_recovery_pitch = self.vehicle_state.pitch 

                    ### ÖNCE STALL KORUMASI
                    ### Eğer hızımız  düşükse hedeflediğimiz G yükünü vermek için burnu daha fazla kaldırmamız gerekiyor
                    ### Bu da hücum açısını arttırıp aracın havaya tutunmasını imkansız hale getiriyor ve stall'a giriyoruz
                    ### Bunun için eğer araç stall olmayacaksa G hedefini dene, şeklinde bir kontrol uyguluyoruz
                    ### Stall kontrolü G kontrolümüzü bastırıyor yani
                    if true_speed < self.kamikaze_config.STALL_SPEED_MARGIN:
                        ### Stall'a gireceksek burnu kaldırmayı durdurup thrust'ı arttırıyoruz
                        target_pitch_rad = math.radians(self.target_recovery_pitch)
                        pitch_up_rate_deg = 0.0
                        self.send_attitude_setpoint(0.0, target_pitch_rad, 
                                                     self.recovery_yaw_rad, thrust=1.0)
                        self.get_logger().warn(f"STALL UYARISI ALOOOOO! Hız: {true_speed:.1f} m/s")
                        
                    else:
                        
                        ### EĞER STALL RİSKİ YOKSA G KONTROLÜ
                        ### pitch rate için radyan cinsinden üst sınır
                        max_safe_q_rad = math.radians(self.kamikaze_config.MAX_SAFE_PITCH_RATE_DEG)
                        ### mevcut pitch
                        pitch_rad = math.radians(self.vehicle_state.pitch)

                        ### dönüş hızını belirlerken üç ayrı kontrol yapıp en uygun oalnı seçeceğiz

                        ### Mevcut hızıda maksimum dönüş hızını kullanaırsan ne kadar G yükü biner ?
                        ### Bu fiziksel bir sınır bunu geçersek stall'a düşeriz
                        ### Anderson Hocamın denklemi: n_max = (q * V / g) + cos(pitch) 
                        max_physical_g = (max_safe_q_rad * true_speed / 9.81) + math.cos(pitch_rad)

                        ### G yükünü 0 dan 3.4 e çıkarmak kanatları kırabilir.
                        ### Bu yüzden G yükünü saniyede ne kadar arttırabileceğimiz ile ilgili bir sınır kullanıyoruz
                        ### Bu fiziksel bir sınır bunu geçersek aknatlar kırılabilir
                        ### Bu sınırı kullanırsak ne kadar G yükü biner ?
                        self.smoothed_target_g += self.kamikaze_config.MAX_G_RATE * dt

                        ### G hesaplarımızdan küçük olanı seçiyoruz
                        active_target_g = min(self.smoothed_target_g, max_physical_g)

                        ### G hesabımızın hedeflediğimiz (güvenli) G'den yüksek olmadığından emin oluyoruz
                        if active_target_g > self.kamikaze_config.TARGET_RECOVERY_G:
                            active_target_g = self.kamikaze_config.TARGET_RECOVERY_G

                        ### Bu döngüde hedeflediğimiz G kuvvetine ulaşmamız için gereken dönüş hızını hesaplıyoruz
                        ### Anderson Hocamın denklemi: q = g(n - cos(pitch)) / V
                        q_safe_rad = (active_target_g - math.cos(pitch_rad)) * 9.81 / true_speed
                        pitch_up_rate_deg = math.degrees(q_safe_rad)

                        ### Eğer uçak hedef G ye ulaşmış ise dönüşü kesmek isteyecektir (Daha fazla G üretmemek için)
                        ### Ama bizim kaçış anında burnu sürekli yukarı kaldırmamız gerekiyor ki düşmeyelim
                        ### Bu yüzden G kontrolü düşük bir dönüş hızı hesaplasa bile biz onu baskılayıp burnu döndürüyoruz
                        pitch_up_rate_deg = max(
                            self.kamikaze_config.MIN_SAFE_PITCH_RATE_DEG, 
                            pitch_up_rate_deg
                        )

                        ### PX4'e pitch rate setpoint verdiğimde uçak titriyordu.
                        ### Servolar kırılmasın diye ve temiz dönelim diye pitch rate -> pitch dönüşümü yapıyoruz
                        
                        ### Hedeflediğimiz dönüş hızı ile zamanı çarpıp yer değiştirmeyi buluyoruz
                        ### Yer değiştirme burada atradığımız açı yani pitch değişimi
                        ### Bunu hedef pitch'in üzerine ekliyoruz
                        ### Yol = Hız x Zaman
                        self.target_recovery_pitch += pitch_up_rate_deg * dt

                        ### Hedef pitch tırmanma açımızı geçtiyse
                        ### Açıyı kitliyoruz ve dengeli tırmanma yapıyoruz 
                        if self.target_recovery_pitch > self.kamikaze_config.MAX_CLIMB_DEG:
                            self.target_recovery_pitch = self.kamikaze_config.MAX_CLIMB_DEG

                        ### Radyana çeviriyoruz
                        target_pitch_rad = math.radians(self.target_recovery_pitch)
                        ### Hedef açıyı PX4'e gönderiyoruz 
                        self.send_attitude_setpoint(0.0, target_pitch_rad, self.recovery_yaw_rad, thrust=0.85)

                        self.get_logger().info(
                            f"\n----------KAÇIŞ-----------\n"
                            f"Gerçek Hız    : {true_speed:.1f} m/s\n"
                            f"Fiziksel Max G: {max_physical_g:.2f} G (Hıza göre sınır)\n"
                            f"Aktif Hedef G : {active_target_g:.2f} G (Uygulanan)\n"
                            f"Fiziksel Hız  : {pitch_up_rate_deg:.1f} deg/s\n"
                            f"Mevcut Açı    : {self.vehicle_state.pitch:.1f} deg\n"
                            f"Hedef Açı     : {self.target_recovery_pitch:.1f} deg\n"
                            f"İrtifa        : {self.vehicle_state.alt_amsl:.1f} m\n"
                            f"Ölçülen G Yükü: {self.vehicle_state.n:.2f} G\n"
                            f"Ölçülen ham G Yükü: {self.vehicle_state.n_raw:.2f} G\n"
                            f"Kaçışın: {self.recovery_timer}. saniyesindeyiz\n"
                        )

                        self.recovery_timer += dt

                        ### Durum geçişi kontrolü
                        ### Eğer hedef pitch 0 dan büyükse (burun ufuktan yukarı kalkmışsa)
                        ### Ve araç yükselmeye başladıysa (z ekseninde yukarı hızlanıyorsa)
                        ### Kaçış başarılıdır. Tırmanma aşamasına geçiyoruz
                        if self.target_recovery_pitch >= 0.0 and self.vehicle_state.vz < -2.0:
                            self.node_state = NodeState.CLIMBING_TO_SAFE_ALT
                            self.get_logger().info("Kaçış tamamlandı, güvenli irtifaya tırmanılıyor.")

                case NodeState.CLIMBING_TO_SAFE_ALT:
                    self.send_offboard_hearthbeat(False, False, True)

                    self.get_logger().info(
                        f"\n----------TIRMANMA-----------\n"
                        f"Mevcut Açı    : {self.vehicle_state.pitch:.1f} deg\n"
                        f"İrtifa        : {self.vehicle_state.alt_amsl:.1f} m\n"
                        f"Ölçülen G Yükü: {self.vehicle_state.n:.2f} G\n"
                        f"Ölçülen ham G Yükü: {self.vehicle_state.n_raw:.2f} G\n"
                    )

                    self.send_attitude_setpoint(
                        roll=0.0,
                        pitch=math.radians(self.kamikaze_config.MAX_CLIMB_DEG),
                        yaw=self.recovery_yaw_rad,
                        thrust=0.75
                    )
                    
                    safe_fly_alt_amsl = self.home_position.start_pos_alt_amsl + self.kamikaze_config.SAFE_FLY_ALT_AGL
                    if self.vehicle_state.alt_amsl >= safe_fly_alt_amsl:
                        self.node_state = NodeState.PREPARE_LOITER

                case NodeState.PREPARE_LOITER:
                    
                    ### Güvenli irtifaya ulaştıktan sonra bir kaç göngü boyunca düz uçuş yapıyoruz
                    ### PX4'ün enerji kontrolü iyice çalışıp aracı dengelesin
                    self.send_offboard_hearthbeat(False, False, True)
                    self.send_attitude_setpoint(
                        roll=0.0,
                        pitch=math.radians(0.0),
                        yaw=self.recovery_yaw_rad,
                        thrust=0.75
                    )
                    self.loiter_prep_counter += 1

                    ### 20 döngü = 1 saniye (timer 50 milisaniye de bir çalışıyor)
                    if self.loiter_prep_counter >= 20:
                        self.node_state = NodeState.SENDING_LOTER_COMMAND

                case NodeState.SENDING_LOTER_COMMAND:

                    ### Görevi tamamlamak için loiter'a geçiriyoruz
                    self.send_offboard_hearthbeat(False, False, True)  
                    self.send_attitude_setpoint(
                        roll=0.0,
                        pitch=math.radians(0.0),
                        yaw=self.recovery_yaw_rad,
                        thrust=0.75
                    )

                    self.send_loiter_command()
                    self.node_state = NodeState.AWAITING_LOTER_ACK

                case NodeState.AWAITING_LOTER_ACK:
                    self.send_offboard_hearthbeat(False, False, True)  
                    self.send_attitude_setpoint(
                        roll=0.0,
                        pitch=math.radians(0.0),
                        yaw=self.recovery_yaw_rad,
                        thrust=0.75
                    )                  
                    ### Durum değişimi için ACK bekleniyor
                    pass
                case NodeState.COMPLETED:
                    self.get_logger().info("Görev tamamlandı. Loiter modundayız.", once=True)

                case NodeState.ERROR:
                    pass

        except Exception as e:
            self.get_logger().error(f"Error in timer callback: {str(e)}\n{traceback.format_exc()}")

    def vehicle_global_position_sub_callback(self, msg:VehicleGlobalPosition):
        
        self.vehicle_state.lat_deg = msg.lat
        self.vehicle_state.lon_deg = msg.lon
        self.vehicle_state.alt_amsl = msg.alt 

        if self.home_position is None:
            self.home_position = HomePosition()
            self.home_position.start_pos_lat_deg = msg.lat
            self.home_position.start_pos_lon_deg = msg.lon
            self.home_position.start_pos_alt_amsl = msg.alt

            self.get_logger().info(
                f"--- PİST KAYDEDİLDİ ---\n"
                f"Lat: {self.home_position.start_pos_lat_deg:.7f}\n"
                f"Lon: {self.home_position.start_pos_lon_deg :.7f}\n"
                f"Alt: {self.home_position.start_pos_alt_amsl:.2f}m\n"
            )
            
    def vehicle_local_position_sub_callback(self, msg:VehicleLocalPosition):
        self.vehicle_state.vx = msg.vx
        self.vehicle_state.vy = msg.vy
        self.vehicle_state.vz = msg.vz

    def vehicle_attitude_sub_callback(self, msg:VehicleAttitude):
        
        roll, pitch, yaw = self.quaternion_to_euler(msg.q)
        
        self.vehicle_state.roll = math.degrees(roll)
        self.vehicle_state.pitch = math.degrees(pitch)
        self.vehicle_state.yaw = math.degrees(yaw)

    def vehicle_command_ack_sub_callback(self, msg:VehicleCommandAck):

        ### Gönderdiğimiz komuta px4 içinde kabul edilip edilmediğini kontrol ediyoruz
        ### Sadece ARM ve TAKEOFF komutlarını izleyeceğiz
        expected_cmds = (
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF,
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
        )

        ### Harici komutları görmezden geliyoruz
        if msg.command not in expected_cmds:
            return
       
        match(msg.result):

            ### VEHICLE_CMD_RESULT_ACCEPTED = komut kabul edildi
            ### Durumu güncelliyoruz
            case VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
                if msg.command == VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM:
                    self.get_logger().info("ARM KABUL EDİLDİ -> Takeoff'a geçiliyor.")
                    self.node_state = NodeState.SENDING_TAKEOFF_COMMAND

                elif msg.command == VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF:
                    self.get_logger().info("TAKEOFF KABUL EDİLDİ -> Yükselme bekleniyor.")
                    self.node_state = NodeState.AWAITING_TAKEOFF
                
                elif msg.command == VehicleCommand.VEHICLE_CMD_DO_SET_MODE:
                    if self.node_state == NodeState.AWAITING_TRANSITON_ACK:
                        self.get_logger().info("OFFBOARD'A GEÇİŞ KABUL EDİLDE -> Kamikaze konumuna yöneliniyor.")
                        self.node_state = NodeState.FLYING_TO_KAMIKAZE_POINT
                    elif self.node_state == NodeState.AWAITING_LOTER_ACK:
                        self.get_logger().info("LOİTER KABUL EDİLDİ. Görev tamamlandı.")
                        self.node_state = NodeState.COMPLETED

            ### VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED = Sistem meşgul ya da şartlar henüz oluşmadı.
            ### Tekrar komut gönderiyoruz
            case VehicleCommandAck.VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED:
                if msg.command == VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM:
                    self.send_arm_command()
                elif msg.command == VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF:
                    self.send_takeoff_command()
                elif msg.command == VehicleCommand.VEHICLE_CMD_DO_SET_MODE:
                    if self.node_state == NodeState.AWAITING_TRANSITON_ACK:
                        self.send_offboard_transition_signal()
                    elif self.node_state == NodeState.AWAITING_LOTER_ACK:
                        self.send_loiter_command()
 
            ### VEHICLE_CMD_RESULT_DENIED = Komut geçersiz veya parametreler yanlış.
            case VehicleCommandAck.VEHICLE_CMD_RESULT_DENIED:
                self.get_logger().info(
                    f"DENIED: command={msg.command}, result={msg.result}"
                )
                self.node_state = NodeState.ERROR

            ### VEHICLE_CMD_RESULT_FAILED = yürütme başarısız 
            case VehicleCommandAck.VEHICLE_CMD_RESULT_FAILED:
                self.get_logger().info(
                    f"FAILED: command={msg.command}, result={msg.result}"
                )
                self.node_state = NodeState.ERROR

            ### VEHICLE_CMD_RESULT_UNSUPPORTED = desteklenmeyen komut (bu duruma girmez herhalde ama yine de ekledim)
            case VehicleCommandAck.VEHICLE_CMD_RESULT_UNSUPPORTED:
                self.get_logger().info(
                    f"UNSUPPORTED: command={msg.command}, result={msg.result}"
                )
                self.node_state = NodeState.ERROR

    def send_arm_command(self):
        try:
            msg = VehicleCommand()
            msg.timestamp = self.get_clock().now().nanoseconds//1000
            msg.command = VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM
            msg.param1 = 1.0 ### arm-disarm/ 1.0 => arm
            msg.target_system = 1 
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True

            self.vehicle_command_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Error sending arm command: {str(e)}")

    def vehicle_acceleration_sub_callback(self, msg: VehicleAcceleration):
        ax = msg.xyz[0]
        ay = msg.xyz[1]
        az = msg.xyz[2]

        ### Ham G 
        g_raw = math.sqrt(ax**2 + ay**2 + az**2) / 9.80665

        ### Filteli G
        g_filtered = self.g_estimator.filter(ax, ay, az)

        self.vehicle_state.n = g_filtered
        self.vehicle_state.n_raw = g_raw 

    def send_loiter_command(self):
        msg = VehicleCommand()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
        msg.param1 = 1.0   # MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        msg.param2 = 4.0   # PX4_CUSTOM_MAIN_MODE enumu 4 numara
        msg.param3 = 3.0   # PX4_CUSTOM_SUB_MODE_AUTO enumu 3 numara
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_publisher.publish(msg)

    def send_takeoff_command(self):
        try:
            msg = VehicleCommand()
            msg.timestamp = self.get_clock().now().nanoseconds//1000
            msg.command = VehicleCommand.VEHICLE_CMD_NAV_TAKEOFF
            msg.param1 = self.min_takeoff_pitch ### pitch/ Minimum tırmanma açısı
            msg.param4 = nan ### yaw/ nan => burun doğrultusunda kalkış 
            msg.param5 = nan ### lat/ nan => enlem kontrolü yapmayacağız
            msg.param6 = nan ### lon/ nan => boylam kontrolü yapmayacağız
            msg.param7 = self.target_altitude_amsl ### alt/ hedef irtifa
            msg.target_system = 1
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True

            self.vehicle_command_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Error sending takeoff command: {str(e)}")
    
    def send_offboard_hearthbeat(self, position: bool, velocity: bool, attitude: bool):
        try:
            msg = OffboardControlMode()
            msg.timestamp = self.get_clock().now().nanoseconds//1000

            
            msg.position = position
            msg.velocity = velocity
            msg.acceleration = False
            msg.attitude = attitude
            msg.body_rate = False

            msg.thrust_and_torque = False
            msg.direct_actuator = False

            self.offboard_control_mode_publisher.publish(msg)

        except Exception as e:
            self.get_logger().error(f"Error sending offboard hearthbeat: {str(e)}")
    
    def send_offboard_transition_signal(self):
        try:
            msg = VehicleCommand()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000  
            msg.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
            msg.param1 = 1.0   
            msg.param2 = 6.0   
            msg.target_system = 1
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True

            self.vehicle_command_publisher.publish(msg)
            self.get_logger().info("OFFBOARD mode command gönderildi.")

        except Exception as e:
            self.get_logger().error(f"Error sending offboard transition signal: {str(e)}")

    def send_trajectory_pos_setpoint(self, x: float, y: float, z: float, yaw: float = 0.0):
        try:
            msg = TrajectorySetpoint()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000

            msg.position = [x, y, z]
            msg.velocity = [nan, nan, nan]
            msg.acceleration = [nan, nan, nan]
            msg.yaw = yaw
            msg.yawspeed = nan

            self.trajectory_setpoint_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Error sending offboard setpoint: {str(e)}")

    def send_trajectory_vel_setpoint(self, v1: float, v2: float, v3: float, yaw: float = 0.0):
        try:
            msg = TrajectorySetpoint()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000

            msg.position = [nan, nan, nan] 
            msg.velocity = [v1, v2, v3]
            msg.acceleration = [nan, nan, nan]
            msg.yaw = yaw
            msg.yawspeed = nan

            self.trajectory_setpoint_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Error sending offboard setpoint: {str(e)}")

    ### Radyan cinsinden alıyor paremetreleri
    def send_attitude_setpoint(self, roll, pitch, yaw, thrust: float = 0.0):
        try:
            msg = VehicleAttitudeSetpoint()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000

            
            q = self.euler_to_quaternion(roll, pitch, yaw)
            
            msg.q_d = [float(q[0]), float(q[1]), float(q[2]), float(q[3])]
            
            
            msg.thrust_body = [float(thrust), 0.0, 0.0]

            self.attitude_setpoint_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Attitude setpoint gönderilirken hata: {str(e)}")

    def set_diving_pos(self):

        R = 6378137.0

        # 1) Dalış mesafesi
        gamma = math.radians(self.kamikaze_config.DIVING_DEG)   # dalış açısı radyan
        distance = self.kamikaze_config.DIVING_HIGHT / math.tan(gamma)  # metre

        # 2) Mevcut konum ve QR konumunu radyana çevir
        lat1 = math.radians(self.vehicle_state.lat_deg)
        lon1 = math.radians(self.vehicle_state.lon_deg)

        lat2 = math.radians(self.qr_lat)
        lon2 = math.radians(self.qr_lon)

        # 3) Uçaktan QR'a heading (bearing) hesapla
        dlon = lon2 - lon1

        x = math.sin(dlon) * math.cos(lat2)
        y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)

        theta = math.atan2(x, y)   # QR'a doğru heading (radyan)

        # 4) Dalış başlangıcı QR'ın arkasında olacağı için 180 derece ekle
        theta_back = theta + math.pi

        # 5) QR'dan distance kadar geri git (forward geodesic)
        delta = distance / R

        diving_lat = math.asin(
            math.sin(lat2) * math.cos(delta) +
            math.cos(lat2) * math.sin(delta) * math.cos(theta_back)
        )

        diving_lon = lon2 + math.atan2(
            math.sin(theta_back) * math.sin(delta) * math.cos(lat2),
            math.cos(delta) - math.sin(lat2) * math.sin(diving_lat)
        )

        # 6) Sonucu dereceye çevir
        diving_lat_deg = math.degrees(diving_lat)
        diving_lon_deg = math.degrees(diving_lon)
        diving_alt_amsl = self.home_position.start_pos_alt_amsl + self.kamikaze_config.DIVING_HIGHT

        [n, e, d] = self.global_to_local(diving_lat_deg, diving_lon_deg, diving_alt_amsl)

        if self.diving_pos is None:
            self.diving_pos = DivingPosition()

        self.diving_pos.diving_pos_n = n
        self.diving_pos.diving_pos_e = e
        self.diving_pos.diving_pos_d = d 

    def global_to_local(self,
                        lat_deg: float,
                        lon_deg: float,
                        alt_amsl: float) -> Tuple[float, float, float]: 
        """
        Convert global WGS84 (lat, lon, alt AMSL) to local NED frame (meters).

        Returns:
            north (m), east (m), down (m)
        """

        if self.home_position is None:
            raise RuntimeError("Home position not available!")

        R = 6378137.0  # Earth radius (WGS84)

        # Home reference (AMSL)
        home_lat_deg = self.home_position.start_pos_lat_deg
        home_lon_deg = self.home_position.start_pos_lon_deg
        home_alt_amsl = self.home_position.start_pos_alt_amsl

        # Degrees → radians
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        home_lat = math.radians(home_lat_deg)
        home_lon = math.radians(home_lon_deg)

        # Differences
        dlat = lat - home_lat
        dlon = lon - home_lon

        # Equirectangular approximation (küçük mesafeler için çok iyi)
        north = dlat * R
        east = dlon * R * math.cos(home_lat)

        # PX4 NED → Down pozitif
        down = home_alt_amsl - alt_amsl

        return float(north), float(east), float(down)

    def euler_to_quaternion(self, roll, pitch, yaw) -> Tuple[float, float, float, float]:
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy

        return [qw, qx, qy, qz]

    def quaternion_to_euler(self, q):
        qw, qx, qy, qz = q

        # Roll
        sinr_cosp = 2 * (qw * qx + qy * qz)
        cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        # Pitch
        sinp = 2 * (qw * qy - qz * qx)
        pitch = math.asin(max(-1.0, min(1.0, sinp)))

        # Yaw
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw

    def is_ready_to_dive(self,
                         target_n: float,
                         target_e: float,
                         target_d: float,
                         horizontal_tol: float = 8.0,
                         vertical_tol: float = 5.0) -> bool:

        current_n, current_e, current_d = self.global_to_local(
            self.vehicle_state.lat_deg,
            self.vehicle_state.lon_deg,
            self.vehicle_state.alt_amsl
        )

        dn = target_n - current_n
        de = target_e - current_e
        dd = target_d - current_d

        horizontal_dist_sq = dn*dn + de*de
        vertical_error = abs(dd)

        agl = self.vehicle_state.alt_amsl - self.home_position.start_pos_alt_amsl

        return (
            horizontal_dist_sq < horizontal_tol**2 and
            vertical_error < vertical_tol and
            agl >= 100.0
        )
        
    def compute_heading_to_qr(self,
                          qr_lat: float,
                          qr_lon: float,
                          qr_alt: float) -> float:
 
        # Mevcut konumu NED'e çevir
        current_n, current_e, _ = self.global_to_local(
            self.vehicle_state.lat_deg,
            self.vehicle_state.lon_deg,
            self.vehicle_state.alt_amsl
        )

        # QR konumunu NED'e çevir
        target_n, target_e, _ = self.global_to_local(
            qr_lat,
            qr_lon,
            qr_alt
        )

        dn = target_n - current_n
        de = target_e - current_e

        # NED sisteminde yaw:
        # 0 rad = North
        # +pi/2 = East
        yaw = math.atan2(de, dn)

        return yaw

def main(args=None):
    rclpy.init(args=args)
    node = Kamikaze()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node._log_rows:
            try:
                df = pd.DataFrame(node._log_rows)
                with pd.ExcelWriter(node._log_filename, engine="openpyxl") as writer:
                    df.to_excel(writer, sheet_name="Tüm Fazlar", index=False)
                    for phase_name, group in df.groupby("phase"):
                        group.to_excel(writer, sheet_name=phase_name[:31], index=False)
                print(f"[LOG] Kaydedildi: {node._log_filename}")
            except Exception as e:
                print(f"[LOG] Kayıt hatası: {str(e)}")
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()