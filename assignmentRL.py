from pysimbotlib.core import PySimbotApp, Robot
from kivy.config import Config
# Force the program to show user's log only for "info" level or more. The info log will be disabled.
Config.set('kivy', 'log_level', 'info')

import csv
import random
import pandas as pd
import numpy as np
import multiprocessing
import os

alpha = 0.5
gamma = 0.9

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.99995

rt = 0
SM = 0
action = 0

state_values = []
accumulated_reward = 0
max_q = list()

# generate a random multi dimensions array, value will between 0 and 1
Q = np.random.rand(2,2,2,2,2,2,2)

print('init Q -------> ',Q)
at = 0
st0 = 0
st1 = 0
st2 = 0
st3 = 0
st4 = 0
sm = 0

# ตัวแปรนับจำนวนรอบการทำงานทั้งหมดเพื่อนำไปทำแกน X (Iteration)
total_iterations = 0

class RL_Robot(Robot):

    def update(self):
        global action, numIterations
        global rt, at, st0, st1, st2, st3, st4, sm
        global total_iterations
        global epsilon
        
        # เพิ่ม Counter ทุกครั้งที่หุ่นยนต์ทำงาน 1 สเต็ป
        total_iterations += 1

        ir_values = self.distance()  # distance range [0, 100]
        target = self.smell()        # angle range [-180, 180]
        
        self.just_eat = False

        if target > 180:
            target = target-360
        
        FIR = int(self.distance()[0] < 10)
        LIR = int(self.distance()[7] < 10)
        RIR = int(self.distance()[1] < 10)
        LLIR = int(self.distance()[6] < 10)
        RRIR = int(self.distance()[2] < 10)
        
        if(target >= 0):
            SM = 0
        elif(target < 0):
            SM = 1
 
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay

        # 2. ตัดสินใจว่าจะ "สุ่ม" หรือ "ใช้ความรู้"
        if random.random() > epsilon:
            # ใช้ความรู้ (Exploitation) - เลือก Action ที่ Q-Value สูงสุด
            action = 0
            if(Q[0][FIR][LIR][RIR][LLIR][RRIR][SM] > Q[1][FIR][LIR][RIR][LLIR][RRIR][SM]):
                action = 0
            if(Q[1][FIR][LIR][RIR][LLIR][RRIR][SM] > Q[0][FIR][LIR][RIR][LLIR][RRIR][SM]):
                action = 1
        else: 
            # สุ่มสำรวจทาง (Exploration)
            action = np.random.randint(0,2)
           
        # turn right
        if(action == 0):
            self.turn(20)
            self.move(5)
            if self.stuck:
                rt = -100
            elif self.just_eat:
                rt = 80
            elif (abs(target) < 15):
                rt = 2 
            else: 
                rt = -0.1 - (abs(target)/180)
            
            Q[at][st0][st1][st2][st3][st4][sm] += alpha * (rt + gamma*self.max_q_table(FIR,LIR,RIR,LLIR,RRIR,SM)-Q[at][st0][st1][st2][st3][st4][sm])
            at = action; st0 = FIR; st1 = LIR; st2 = RIR; st3 = LLIR; st4 = RRIR; sm = SM

        # turn left
        elif(action == 1):
            self.turn(-20)
            self.move(5)
            if self.stuck:
                rt = -100
            elif self.just_eat:
                rt = 80
            elif (abs(target) < 15):
                rt = 2 
            else: 
                rt = -0.1 - (abs(target)/180)
            
            Q[at][st0][st1][st2][st3][st4][sm] += alpha * (rt + gamma*self.max_q_table(FIR,LIR,RIR,LLIR,RRIR,SM)-Q[at][st0][st1][st2][st3][st4][sm])
            at = action; st0 = FIR; st1 = LIR; st2 = RIR; st3 = LLIR; st4 = RRIR; sm = SM

        # ---------------- ส่วนการบันทึกข้อมูลสำหรับวาดกราฟ ----------------
        # ให้บันทึกผลทุกๆ 50 Iterations เพื่อไม่ให้โปรแกรมทำงานหนักเกินไปและกราฟจะสมูท
        if total_iterations % 50 == 0:
            eat_rate = self.eat_count / total_iterations
            hit_rate = self.collision_count / total_iterations
            with open('Graph_Rates.csv', 'a', newline='') as f:
                csv_writer = csv.writer(f)
                csv_writer.writerow([total_iterations, eat_rate, hit_rate])

    def record_max_q(self):
        with open('Max_Q.csv', 'a', newline='') as out_file:
            csv_writer = csv.writer(out_file)
            for data in max_q:
                csv_writer.writerow(list([data]))

    def max_q_table(self,FIR,LIR,RIR,LLIR,RRIR,SM):
        action0 = Q[0][st0][st1][st2][st3][st4][sm]
        action1 = Q[1][st0][st1][st2][st3][st4][sm]
        max_value = max(list([action0,action1]))
        max_q.append(max_value)
        return max_value       

    def record_collisions(self):
        print("Eat Count: {0}".format(self.eat_count))
        print("Collision Count: {0}".format(self.collision_count))
        
        data = [self.eat_count, self.collision_count, self._sm.score]
        with open('Collsions_Count.csv', 'a', newline='') as out_file:
            csv_writer = csv.writer(out_file)
            csv_writer.writerow(data)


# ==========================================================
# ส่วนของการวาดกราฟแบบ 2 Subplots บน-ล่าง
# ==========================================================
def run_live_graph():
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    import pandas as pd

    # สร้างเลย์เอาต์กราฟ 2 แถว 1 คอลัมน์ (บน-ล่าง)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8))
    fig.canvas.manager.set_window_title('Training Progress')

    def animate(i):
        if not os.path.exists('Graph_Rates.csv'):
            return
        try:
            # โหลดข้อมูล Iteration, Eat Rate, Hit Rate
            data = pd.read_csv('Graph_Rates.csv', names=['Iteration', 'EatRate', 'HitRate'])
            if len(data) < 2:
                return
            
            iterations = data['Iteration'].tolist()
            eat_rates = data['EatRate'].tolist()
            hit_rates = data['HitRate'].tolist()

            # วาดกราฟ Eat rate (ด้านบน)
            ax1.clear()
            ax1.plot(iterations, eat_rates, color='tab:blue')
            ax1.set_title('Eat rate')
            ax1.set_ylabel('Rate')
            ax1.set_xlabel('Iteration')

            # วาดกราฟ Hit rate (ด้านล่าง)
            ax2.clear()
            ax2.plot(iterations, hit_rates, color='tab:blue')
            ax2.set_title('Hit rate')
            ax2.set_ylabel('Rate')
            ax2.set_xlabel('Iteration')

            # จัดระเบียบระยะห่างระหว่างกราฟ
            fig.tight_layout()
        except Exception:
            pass # ป้องกันโปรแกรมเด้ง

    # อัปเดตกราฟทุก 1 วินาที
    ani = animation.FuncAnimation(fig, animate, interval=1000)
    plt.show()


# ==========================================================
# Main: เริ่มการทำงาน
# ==========================================================
if __name__ == '__main__':
    # เคลียร์ไฟล์ประวัติกราฟเก่าทิ้งก่อนเริ่มรอบใหม่
    if os.path.exists('Graph_Rates.csv'):
        os.remove('Graph_Rates.csv')

    # เปิด Process กราฟ
    graph_process = multiprocessing.Process(target=run_live_graph)
    graph_process.start()

    # เปิดหน้าต่างหุ่นยนต์
    app = PySimbotApp(robot_cls=RL_Robot, num_robots=1, max_tick=100000, simulation_forever=True)
    
    try:
        app.run()
    finally:
        # ปิดกราฟเมื่อปิดหน้าต่างหุ่นยนต์
        graph_process.terminate()
        graph_process.join()